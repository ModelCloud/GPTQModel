# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused Gemma 4 expert banks, independent packed-weight oracles, and paged vision generation."""

import json
from collections import defaultdict

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights


def _source(directory):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    config = Gemma4Config(
        text_config={
            "vocab_size": 96, "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "global_head_dim": 32,
            "num_global_key_value_heads": 1, "attention_k_eq_v": True, "sliding_window": 5,
            "layer_types": ["sliding_attention", "full_attention"], "use_bidirectional_attention": "vision",
            "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0, "enable_moe_block": True,
            "num_experts": 4, "top_k_experts": 2, "moe_intermediate_size": 32, "eos_token_id": None,
        },
        vision_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
            "num_key_value_heads": 4, "head_dim": 8, "patch_size": 2, "pooling_kernel_size": 2,
            "position_embedding_size": 16, "use_clipped_linears": False, "standardize": True,
        },
        image_token_id=89, video_token_id=90, audio_token_id=91, bos_token_id=2, eos_token_id=None,
        tie_word_embeddings=True,
    )
    torch.manual_seed(803)
    model = Gemma4ForConditionalGeneration(config).eval()
    with torch.no_grad():
        for i, block in enumerate(model.model.language_model.layers):
            block.router.per_expert_scale.copy_(torch.tensor([0.6, 1.15, 1.35, 0.95]))
            block.router.scale.uniform_(0.72, 1.28)
            block.layer_scalar.fill_(0.93 + 0.04 * i)
            block.post_feedforward_layernorm_1.weight.fill_(1.13)
            block.post_feedforward_layernorm_2.weight.fill_(0.73)
            block.experts.gate_up_proj.normal_(0, 0.09)
            block.experts.down_proj.normal_(0, 0.09)
    directory.mkdir()
    raw = config.to_dict() | {"architectures": [type(model).__name__], "auto_map": {"AutoModel": "remote.Hostile"}}
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    weights = {k: v.half().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, directory / "model.safetensors")
    return weights


def _fuse_expert_weights(weights, expert_count):
    for name in tuple(weights):
        if ".experts." not in name:
            continue
        path = name.split(".experts.")[0] + ".experts."
        if path + "gate_up_proj" in weights:
            continue
        experts = [
            [weights.pop(f"{path}{i}.{part}.weight") for part in ("gate", "up", "down")]
            for i in range(expert_count)
        ]
        weights[path + "gate_up_proj"] = torch.stack([torch.cat((gate, up)) for gate, up, _ in experts])
        weights[path + "down_proj"] = torch.stack([down for _, _, down in experts])


def _reference(directory, fmt, group_size, dtype, device="cpu"):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    from gptqmodel_torch.checkpoint import checkpoint_tensors

    config = Gemma4Config.from_dict(json.loads((directory / "config.json").read_text(encoding="utf-8")))
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    # An independent code-unpacking path yields ordinary floating-point linear weights.
    weights = unpack_weights(dict(checkpoint_tensors(directory)), fmt, group_size, dtype)
    reference = Gemma4ForConditionalGeneration(config).eval()
    _fuse_expert_weights(weights, config.text_config.num_experts)
    weights["lm_head.weight"] = weights["model.language_model.token_embedding.weight"]
    # Match the loader's parameter dtype without narrowing computed rotary buffers.
    weights = {key: value.to(dtype) if value.is_floating_point() else value for key, value in weights.items()}
    from tests.test_standalone_llama import released_state_dict

    reference.load_state_dict(released_state_dict(reference, weights), strict=True, assign=True)
    return reference.to(device)


def _requests(image_token, video_token, dtype, device):
    text = {"input_ids": torch.tensor([[2, 7, 11, 6, 15, 9, 31]], device=device)}
    media = [
        ("pixel_values", "image_position_ids", image_token, 1, 1),
        ("pixel_values_videos", "video_position_ids", video_token, 2, 2),
    ]
    requests = [text]
    for pixels_name, positions_name, token, modality, frames in media:
        coords = torch.cartesian_prod(torch.arange(2), torch.arange(4)).to(device)
        patches = torch.linspace(-0.8, 1.1, frames * coords.size(0) * 12, dtype=dtype, device=device)
        ids = torch.tensor([[2, 13, *([token] * (2 * frames)), 5, 31]], device=device)
        patches = patches.reshape(frames, coords.size(0), 12)
        positions = coords.expand(frames, -1, -1)
        options = {}
        if modality == 2:
            options["num_frames_per_video"] = torch.tensor([frames], device=device)
        requests.append({
            "input_ids": ids, pixels_name: patches, positions_name: positions,
            "mm_token_type_ids": (ids == token).long() * modality, **options,
        })
    return requests


def _decoded_tokens(model, requests):
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    events = defaultdict(list)
    for i, request in enumerate(requests):
        inputs = request["input_ids"][0].tolist()
        engine.submit(i, inputs, processor_inputs=request if i else None, max_new_tokens=3)
        for key, token, _ in engine.step():
            events[key].append(token)
    for _ in range(8):
        if all(len(events[key]) == 3 for key in range(len(requests))):
            break
        for key, token, _ in engine.step():
            events[key].append(token)
    return [events[key] for key in range(len(requests))]


@pytest.fixture(scope="module", params=["gemm", "gptq_v2"])
def checkpoint(request, tmp_path_factory):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    root = tmp_path_factory.mktemp(request.param)
    source, packed = root / "source", root / "packed"
    dense = _source(source)
    options = {}
    if request.param == "gptq_v2":
        options["calibration_data"] = [[2, 8, 11, 4, 64, 17], [14, 21, 6, 11, 12, 15]]
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=request.param, **options)
    if request.param == "gemm":
        # Gate and up occupy separate contiguous row ranges inside each expert.
        # Keep expert 0 and 2 distinct to detect either row interchange.
        tensors = dict(checkpoint_tensors(packed))
        path = "model.language_model.layers.0.experts"
        for j in (0, 2):
            gate, up = dense[f"{path}.gate_up_proj"][j].chunk(2)
            for projection, source_weight in (("gate", gate), ("up", up), ("down", dense[f"{path}.down_proj"][j])):
                expected = quantize_awq_weight(source_weight, group_size=16)
                for key, value in expected.items():
                    torch.testing.assert_close(tensors[f"{path}.{j}.{projection}.{key}"], value, rtol=0, atol=0)
    return packed, request.param


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_moe_prepared_inputs_and_interleaved_decode(checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    packed, fmt = checkpoint
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    reference = _reference(packed, fmt, 16, torch.float32, device)
    requests = _requests(model.media_ids[0], model.media_ids[1], torch.float32, device)
    expected_tokens = []
    for request in requests:
        expected = reference(**request, use_cache=True)
        actual = model(**request, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=4e-5, atol=1e-5)
        token = expected.logits[:, -1].argmax(-1, keepdim=True)
        generated = [token.item()]
        for _ in range(2):
            expected = reference(input_ids=token, cache=expected.cache, use_cache=True)
            actual = model(input_ids=token, cache=actual.cache, use_cache=True)
            torch.testing.assert_close(actual.logits, expected.logits, rtol=4e-5, atol=1e-5)
            token = expected.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token.item())
        expected_tokens.append(generated)
    assert expected_tokens[0][0] == model.media_ids[0]
    assert _decoded_tokens(model, requests) == expected_tokens



@pytest.mark.parametrize("diffusion", [False, True], ids=["causal", "diffusion"])
@torch.inference_mode()
def test_bfloat16_router_uses_float32_probabilities_and_gains(checkpoint, diffusion):
    from transformers.models.diffusion_gemma.configuration_diffusion_gemma import DiffusionGemmaTextConfig
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaTextRouter
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

    from gptqmodel_torch import load_checkpoint

    packed, _ = checkpoint
    dtype = torch.bfloat16
    native = load_checkpoint(packed, dtype=dtype)
    text = json.loads((packed / "config.json").read_text(encoding="utf-8"))["text_config"]
    config_cls = DiffusionGemmaTextConfig if diffusion else Gemma4TextConfig
    router_cls = DiffusionGemmaTextRouter if diffusion else Gemma4TextRouter
    reference = router_cls(config_cls.from_dict(text)).to(dtype)
    rows = torch.linspace(-1.2, 0.8, 7 * 64).reshape(7, 64).to(dtype)
    for layer in native.model.language_model.layers:
        reference.load_state_dict(layer.router.state_dict())
        experts, weights = layer.router(rows)
        _, expected_weights, expected_experts = reference(rows)
        assert weights.dtype == torch.float32
        torch.testing.assert_close(experts, expected_experts, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=1e-6)


def test_gemma4_decision_checkpoint_cannot_drop_its_adapter(tmp_path):
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from gptqmodel_torch.checkpoint_inspection import read_config

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "text_config": {"enable_moe_block": True}}), encoding="utf-8",
    )
    assert read_config(tmp_path).model_type == "gemma4"
    (tmp_path / "judge_config.json").write_text(
        json.dumps({"weights_mode": "dual", "adapter_subfolder": "adapter"}), encoding="utf-8",
    )
    destination = tmp_path / "packed"
    with pytest.raises(ValueError, match="Missing JEV decision slot metadata"):
        quantize_checkpoint(tmp_path, destination, group_size=64)
    assert not destination.exists()

@pytest.mark.parametrize("kv_shared_layers,ple_width", [(2, 0), (0, 64)])
def test_gemma4_calibration_rejects_unsupported_replay(tmp_path, kv_shared_layers, ple_width):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "gemma4", "text_config": {
            "enable_moe_block": True, "num_kv_shared_layers": kv_shared_layers, "hidden_size_per_layer_input": ple_width,
        },
    }), encoding="utf-8")
    destination = tmp_path / "packed"
    with pytest.raises(ValueError, match="calibration is unsupported"):
        quantize_checkpoint(tmp_path, destination, group_size=64, checkpoint_format="gptq_v2", calibration_data=[[1, 2]])
    assert not destination.exists()
