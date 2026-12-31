# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-4 multimodal packed projection and request-local adapter parity."""

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import unpack_weights


def _reference(legacy):
    from gptqmodel.models.ports.native.phi4_multimodal.modeling_phi4_multimodal import Phi4MultimodalForCausalLM
    from tests.test_phi4_local_port import _config, _model

    rotary = {
        "rope_type": "longrope", "rope_theta": 10000, "partial_rotary_factor": 0.5,
        "short_factor": [1.0, 1.1], "long_factor": [1.6, 2.1],
    }
    # Keep complete, distinct LoRA values and nontrivial rotary frequencies.
    if legacy:
        return _model(rope_parameters=rotary, partial_rotary_factor=0.5, tie_word_embeddings=False)
    from gptqmodel.models.ports.native.phi4_multimodal.configuration_phi4_multimodal import Phi4MultimodalConfig

    config = _config(rope_parameters=rotary, tie_word_embeddings=False, partial_rotary_factor=0.5).to_dict()
    for key in ("model_type", "audio_processor", "embd_layer", "phi4mm_rope_type", "vision_lora", "speech_lora"):
        config.pop(key, None)
    native = Phi4MultimodalConfig(**config)
    native._attn_implementation = "eager"
    return Phi4MultimodalForCausalLM(native).eval()


def _expected_name(name, legacy):
    name = name.replace(".relative_attn_bias_layer.", ".relative_attention_bias_layer.")
    if "model.embed_tokens_extend.image_embed." in name:
        name = (
            name.replace(".head.self_attn.", ".head.attention.")
            .replace(".mlp.up.", ".mlp.fc1.")
            .replace(".mlp.down.", ".mlp.fc2.")
        )
        if not legacy:
            name = (
                name.replace(".global_img_feature_extensor", ".glb_GN")
                .replace(".sub_img_feature_extensor", ".sub_GN")
                .replace(".img_projection_up.", ".img_projection.0.")
                .replace(".img_projection_down.", ".img_projection.2.")
            )
        return name
    if "model.embed_tokens_extend.audio_embed." in name:
        for old, new in (
            (".self_attn.q.", ".self_attn.linear_q."),
            (".self_attn.k.", ".self_attn.linear_k."),
            (".self_attn.v.", ".self_attn.linear_v."),
            (".self_attn.out.", ".self_attn.linear_out."),
            (".self_attn.q_proj.", ".self_attn.linear_q."),
            (".self_attn.k_proj.", ".self_attn.linear_k."),
            (".self_attn.v_proj.", ".self_attn.linear_v."),
            (".self_attn.o_proj.", ".self_attn.linear_out."),
        ):
            name = name.replace(old, new)
        if not legacy:
            for old, new in (
                ("up_proj_for_vision_speech", "audio_projection.vision.0"),
                ("down_proj_for_vision_speech", "audio_projection.vision.2"),
                ("up_proj_for_speech", "audio_projection.speech.0"),
                ("down_proj_for_speech", "audio_projection.speech.2"),
                (".gate_up_proj.", ".net.0.linear."),
                (".down.", ".net.2."),
                (".down_proj.", ".net.2."),
            ):
                name = name.replace(old, new)
    return name


def _trace(model, ids, payload, continuation):
    first = model(ids, **payload, use_cache=True)
    step = first
    tokens = []
    for _ in range(3):
        token = step.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        step = model(token, cache=step.cache, use_cache=True, **continuation)
    return first.logits, step.logits, tokens


@pytest.mark.parametrize("legacy", [True, False], ids=["release", "native"])
@pytest.mark.parametrize("kind", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_phi4_media_packed_parity(tmp_path, legacy, kind, device):
    torch.manual_seed(269)
    reference = _reference(legacy)
    source = tmp_path / "source"
    source.mkdir()
    reference.config.to_json_file(source / "config.json")
    original = reference.state_dict()
    save_file(original, source / "model.safetensors")

    packed = tmp_path / "packed"
    quantize_checkpoint(source, packed, checkpoint_format=kind, group_size=16)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 8
    for name, value in original.items():
        if ".lora_" in name or ".embed_tokens_extend." in name:
            torch.testing.assert_close(tensors[_expected_name(name, legacy)], value, atol=0, rtol=0)
    unpacked = unpack_weights(tensors, kind, 16, torch.float32)
    reference.load_state_dict({key: unpacked[_expected_name(key, legacy)] for key in original})
    reference.to(device)
    loaded = load_checkpoint(packed, device=device, dtype=torch.float32)

    img = {
        "image_pixel_values": torch.randn(1, 3, 3, 16, 16, device=device),
        "image_sizes": torch.tensor([[32, 16]], device=device),
        "image_attention_mask": torch.ones(1, 3, 4, 4, dtype=torch.bool, device=device),
    }
    # Mask half the last local tile. The cropped mosaic contributes 3 rows.
    img["image_attention_mask"][0, 2, 2:] = False
    audio = {
        "audio_input_features": torch.randn(2, 25, 8, device=device),
        "audio_embed_sizes": torch.tensor([2, 3], device=device),
        "audio_attention_mask": torch.arange(25, device=device) < torch.tensor([[13], [21]], device=device),
    }
    prefix = [3, 5, 7, 9]
    image_tokens = [60] * 16
    audio_tokens = [61] * 5
    rows = (
        ("text", prefix, {}),
        ("image", prefix + image_tokens + [3], img),
        ("speech", prefix + audio_tokens + [3], audio),
        ("both", prefix + image_tokens + [7] + audio_tokens + [3], img | audio),
    )
    previews = {}
    expected = {}
    engine = loaded.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=4))
    for mode, (label, sequence, tensors) in enumerate(rows):
        ids = torch.tensor([sequence], device=device)
        options = {"input_mode": mode} if legacy else {}
        want, cached, continuation = _trace(reference, ids, tensors | options, options)
        payload = dict(tensors)
        if legacy and mode:
            ids = ids.masked_fill(ids == 60, -1).masked_fill(ids == 61, -10000)
            sequence = ids[0].tolist()
            if "image_pixel_values" not in payload:
                payload["input_image_embeds"] = ids.new_empty(0)
            if "audio_input_features" not in payload:
                payload["input_audio_embeds"] = ids.new_empty(0)
        actual, actual_cached, _ = _trace(loaded, ids, payload, {})
        torch.testing.assert_close(actual, want, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(actual_cached, cached, atol=2e-5, rtol=2e-4)
        engine.submit(label, sequence, max_new_tokens=3, processor_inputs={"input_ids": ids, **payload} if mode else None)
        previews[label] = actual
        expected[label] = continuation
    assert (previews["text"].abs().max() > 0.05).item()
    result = {label: [] for label in expected}
    for step in range(8):
        for label, token, done in engine.step():
            result[label].append(token)
            assert done == (len(result[label]) == 3)
        if step == 0:
            first, second = [engine._active[label].pages for label in ("image", "both")]
            assert set(map(id, first)).isdisjoint(map(id, second))
    assert result == expected
    extended = torch.tensor([prefix * 17], device=device)
    options = {"input_mode": 2} if legacy else {}
    want, want_cached, _ = _trace(reference, extended, options, options)
    actual, actual_cached, _ = _trace(loaded, extended, options, {})
    torch.testing.assert_close(actual, want, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(actual_cached, want_cached, atol=2e-5, rtol=2e-4)
    out = loaded(torch.tensor([prefix], device=device), use_cache=True)
    with pytest.raises(ValueError, match="cannot change"):
        loaded(torch.tensor([[4]], device=device), cache=out.cache, input_mode=2)
    with pytest.raises(ValueError, match="complete image groups"):
        loaded(torch.tensor([[3, 60, 4]], device=device), **img)


def test_phi4_media_normalize_accepts_released_and_canonical_media_keys():
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map
    from gptqmodel_torch.dimensions import model_dimensions
    from gptqmodel_torch.phi4_media import StandalonePhi4Media

    for legacy in (True, False):
        reference = _reference(legacy)
        cfg = model_dimensions(
            dict(
                reference.config.to_dict(),
                quantization_config={
                    "bits": 4,
                    "group_size": 16,
                    "quant_method": "awq",
                    "format": "gemm",
                    "checkpoint_format": "gemm",
                },
            )
        )
        with torch.device("meta"):
            standalone = StandalonePhi4Media(cfg)
        canonical_keys = list(reference.state_dict())
        released_keys = [_expected_name(key, legacy) for key in canonical_keys]
        expected_targets = set(runtime_checkpoint_key_map(standalone, released_keys).values())
        actual_targets = set(runtime_checkpoint_key_map(standalone, canonical_keys).values())
        assert actual_targets == expected_targets
        if not legacy:
            hf_native = [
                key.replace(".self_attn.q.", ".self_attn.q_proj.")
                .replace(".self_attn.k.", ".self_attn.k_proj.")
                .replace(".self_attn.v.", ".self_attn.v_proj.")
                .replace(".self_attn.out.", ".self_attn.o_proj.")
                .replace(".feed_forward_in.down.", ".feed_forward_in.down_proj.")
                .replace(".feed_forward_out.down.", ".feed_forward_out.down_proj.")
                if ".audio_embed." in key
                else key
                for key in canonical_keys
            ]
            assert set(runtime_checkpoint_key_map(standalone, hf_native).values()) == expected_targets
