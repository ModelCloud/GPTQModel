# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import released_state_dict
from tests.test_standalone_qwen2_vl import _glm_fuse_reference_experts, _glm_unpacked_state


def _source(root):
    from safetensors.torch import save_file
    from transformers import Qwen3OmniMoeThinkerConfig, Qwen3OmniMoeThinkerForConditionalGeneration

    config = Qwen3OmniMoeThinkerConfig(
        audio_token_id=3, image_token_id=4, video_token_id=5,
        audio_start_token_id=6, audio_end_token_id=7, vision_start_token_id=8, vision_end_token_id=9,
        position_id_per_seconds=13,
        text_config={
            "hidden_size": 32, "vocab_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 32, "moe_intermediate_size": 32,
            "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": True,
            "rope_parameters": {"rope_type": "default", "rope_theta": 71., "mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 2, "hidden_size": 16, "intermediate_size": 24, "num_heads": 2, "out_hidden_size": 32,
            "num_position_embeddings": 16, "patch_size": 2, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "deepstack_visual_indexes": [0, 1],
        },
        audio_config={
            "d_model": 16, "num_mel_bins": 8, "encoder_ffn_dim": 32, "encoder_attention_heads": 2,
            "encoder_layers": 2, "downsample_hidden_size": 8, "output_dim": 32,
            "n_window": 50, "n_window_infer": 100, "max_source_positions": 32,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3517)
        model = Qwen3OmniMoeThinkerForConditionalGeneration._from_config(config, attn_implementation="eager").eval()
    raw = {
        "model_type": "qwen3_omni_moe", "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "enable_audio_output": True, "thinker_config": config.to_dict(),
    }
    (root / "config.json").write_text(json.dumps(raw))
    weights = {f"thinker.{key}": value.contiguous() for key, value in model.state_dict().items()}
    weights.update({"talker.test.weight": torch.ones(3), "code2wav.test.weight": torch.zeros(5)})
    save_file(weights, root / "model.safetensors")
    return model


def _rows(device):
    rng = torch.Generator().manual_seed(95)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng).to(device)

    def row(ids, **media):
        tokens = torch.tensor([[17, *ids, 29]], device=device)
        return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), **media}

    image = {"pixel_values": tensor(16, 24), "image_grid_thw": torch.tensor([[1, 4, 4]], device=device)}
    video = {"pixel_values_videos": tensor(16, 24), "video_grid_thw": torch.tensor([[2, 2, 4]], device=device),
             "video_second_per_grid": torch.tensor([.23], device=device)}
    audio = {"input_features": tensor(1, 8, 106), "feature_attention_mask": (torch.arange(106, device=device)[None] < 105)}
    short = {"input_features": tensor(1, 8, 23), "feature_attention_mask": torch.ones(1, 23, device=device, dtype=torch.long)}
    return {
        "text": row([23, 24, 25]),
        "image": row([8, 4, 4, 4, 4, 9], **image),
        "alternate": row([8, 4, 4, 4, 4, 9], **dict(image, pixel_values=tensor(16, 24))),
        "video": row([8, 5, 5, 5, 5, 9], **video),
        "audio": row([6, *([3] * 14), 7], **audio),
        "mixed": row([8, 6, 5, 5, 3, 3, 3, 5, 5, 7, 9], **video, **short, use_audio_in_video=True),
    }


def _restore_reference(model, packed):
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    state = {}
    for name, value in _glm_unpacked_state(packed, "cpu").items():
        if not name.startswith("thinker."):
            continue
        name = name.removeprefix("thinker.")
        if name.startswith(("visual.", "audio_tower.")):
            name = "model." + name
        elif name.startswith("model.") and not name.startswith("model.language_model."):
            name = "model.language_model." + name.removeprefix("model.")
        # The packed checkpoint keeps released leaves (``gate_proj`` etc.);
        # canonicalize before fusing the reference's expert bank.
        state[canonicalize_checkpoint_key(name)] = value
    _glm_fuse_reference_experts(state, model.config.text_config.num_experts)
    restored = released_state_dict(model, state)
    # Fused expert banks already use the reference's own names.
    restored.update({name: value for name, value in state.items() if name in model.state_dict()})
    model.load_state_dict(restored)
    model.set_experts_implementation("eager")


def _activation_groups(model, rows):
    observed = []
    projection = model.model.language_model.layers[1].self_attn.q_proj
    with projection.register_forward_pre_hook(lambda _, args: observed.append(args[0].flatten(0, 1))):
        for row in rows:
            if torch.is_tensor(row):
                row = {"input_ids": row, "attention_mask": torch.ones_like(row)}
            model(**row, use_cache=False)
    order = torch.cat(observed).float().square().sum(0).argsort(descending=True, stable=True)
    groups = torch.empty_like(order, dtype=torch.int32)
    groups[order] = torch.arange(order.numel(), dtype=torch.int32) // 16
    return groups


@pytest.mark.parametrize("format", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_qwen3_omni_prepared_media_pack_and_dispatch(tmp_path, format, device):
    from safetensors.torch import load_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source = tmp_path / "source"
    source.mkdir()
    reference = _source(source)
    calibration = None
    if format == "calibrated":
        prepared = _rows("cpu")
        calibration = [prepared["text"]["input_ids"], prepared["image"], prepared["audio"], prepared["mixed"]]
    packed = quantize_checkpoint(
        source, tmp_path / "packed", checkpoint_format="gptq_v2" if calibration else format, group_size=16,
        calibration_data=calibration, desc_act=calibration is not None,
    )
    stored = load_file(packed / "model.safetensors")
    dense = load_file(source / "model.safetensors")
    for key in ["talker.test.weight", "code2wav.test.weight"]:
        assert torch.equal(stored[key], dense[key])
    _restore_reference(reference, packed)
    reference.to(device)
    if calibration is not None and device == "cpu":
        expected = _activation_groups(reference, calibration)
        vision = reference.model.visual
        layers = vision.deepstack_visual_indexes
        vision.deepstack_visual_indexes = []
        without_deepstack = _activation_groups(reference, calibration)
        vision.deepstack_visual_indexes = layers
        assert not expected.equal(without_deepstack)
        assert stored["thinker.model.layers.1.self_attn.q_proj.g_idx"].equal(expected)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    rows = _rows(device)
    wanted, prefill = {}, {}
    for key, row in rows.items():
        first = model(**row, use_cache=True)
        oracle = reference(**row, use_cache=True)
        torch.testing.assert_close(first.logits, oracle.logits, atol=3e-5, rtol=3e-4)
        prefill[key] = first.logits
        token = first.logits[:, -1:].argmax(-1)
        assert token.equal(oracle.logits[:, -1:].argmax(-1))
        second = model(token, cache=first.cache, use_cache=True)
        other = reference(token, cache=oracle.cache, use_cache=True)
        torch.testing.assert_close(second.logits, other.logits, atol=3e-5, rtol=3e-4)
        assert second.logits[:, -1:].argmax(-1).equal(other.logits[:, -1:].argmax(-1))
        wanted[key] = [int(token.item()), int(second.logits[:, -1:].argmax(-1).item())]
    assert (prefill["image"] - prefill["alternate"]).abs().max() > 1e-4
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=6))
    got = {key: [] for key in wanted}
    for key, row in rows.items():
        dispatch.submit(key, row["input_ids"][0].tolist(), processor_inputs=row, max_new_tokens=2)
    for _ in range(30):
        for key, token, _ in dispatch.step():
            got[key].append(token)
        if got == wanted:
            break
    assert got == wanted
