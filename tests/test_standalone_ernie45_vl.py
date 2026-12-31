# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE VL physical layout, modality routing, and packed generation."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _model_config():
    from tests.test_ernie4_5_vl_moe_local_port import tiny_config

    config = tiny_config()
    text = config.text_config
    text.hidden_size = 32
    text.intermediate_size = 48
    text.moe_intermediate_size = [32, 16]
    text.moe_k = 2
    text.moe_num_experts = 3
    text.rope_parameters["mrope_section"] = [3, 3, 2]
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


def _requests(*, wide=False, device="cpu"):
    image_start, image, image_end = (101304, 100295, 101305) if wide else (41, 40, 42)
    video_start, video, video_end = (101306, 103367, 101307) if wide else (44, 43, 45)
    patch = 14 if wide else 2
    width = patch**2 * 3
    generator = torch.Generator().manual_seed(589)
    image_grid = torch.tensor([[1, 4, 4], [1, 2, 2]], device=device)
    video_grid = torch.tensor([[3, 2, 4]], device=device)
    image_values = torch.rand(20, width, generator=generator).to(device)
    video_values = torch.rand(24, width, generator=generator).to(device)

    def media_args(ids, **media):
        tokens = torch.tensor([ids], device=device)
        locations = (tokens == image).long() + (tokens == video).long() * 2
        routed = locations + ((tokens == image_start) | (tokens == image_end))
        routed += ((tokens == video_start) | (tokens == video_end)).long() * 2
        return tokens, dict(mm_token_type_ids=locations, moe_mm_token_type_ids=routed, **media)

    visual = [image_start, *([image] * 4), image_end, 12, image_start, image, image_end]
    video_prompt = [video_start, *([video] * 4), video_end]
    return {
        "text": (torch.tensor([[1, 11, 13, 9, 4, 7]], device=device), {}),
        "images": media_args([1, *visual, 7], pixel_values=image_values, image_grid_thw=image_grid),
        "video": media_args([1, *video_prompt, 9], pixel_values_videos=video_values, video_grid_thw=video_grid),
        "mixed": media_args(
            [1, *visual, 19, *video_prompt, 5], pixel_values=image_values, image_grid_thw=image_grid,
            pixel_values_videos=video_values, video_grid_thw=video_grid,
        ),
    }


def _oracle_state(unpacked, expected):
    def runtime_name(name):
        for block in ("spatial_linear", "temporal_linear"):
            root = f"model.resampler_model.{block}."
            name = name.replace(root + "up.", root + "fc1.").replace(root + "down.", root + "fc2.")
        return name

    state = {}
    for name in expected:
        if name == "lm_head.weight" and name not in unpacked:
            state[name] = unpacked["model.language_model.token_embedding.weight"]
            continue
        prefix, family, projection = name.rpartition(".experts.")
        if projection == "down":
            projection = "down_proj"
        if not family or projection not in ("gate_up_proj", "down_proj"):
            state[name] = unpacked[runtime_name(name)]
            continue
        names = ("gate", "up") if projection == "gate_up_proj" else ("down",)
        state[name] = torch.stack([
            torch.cat([unpacked[f"{prefix}.experts.{i}.{part}.weight"] for part in names], dim=0)
            for i in range(expected[name].size(0))
        ])
    return state


def _release_names(state):
    """Rewrite canonical vendored slots onto the physical publisher spellings."""
    released = {}
    corrections = {}
    for name, value in state.items():
        if name.endswith(".mlp.text_moe.router.weight"):
            name = name.replace(".mlp.text_moe.router.weight", ".mlp.gate.weight")
            value = value.T.contiguous()
        elif name.endswith(".mlp.vision_moe.router.weight"):
            name = name.replace(".mlp.vision_moe.router.weight", ".mlp.gate.weight_1")
            value = value.T.contiguous()
        elif name.endswith((".mlp.text_moe.router.moe_statics.e_score_correction_bias",
                            ".mlp.vision_moe.router.moe_statics.e_score_correction_bias")):
            bank = "text_moe" if ".text_moe." in name else "vision_moe"
            prefix = name.split(f".mlp.{bank}.")[0]
            corrections.setdefault(prefix, {})[bank] = value
            continue
        for block in ("spatial_linear", "temporal_linear"):
            root = f"model.resampler_model.{block}."
            name = name.replace(root + "up.", root + "0.").replace(root + "down.", root + "2.")
        released[name] = value
    for prefix, banks in corrections.items():
        released[prefix + ".mlp.moe_statics.e_score_correction_bias"] = torch.cat(
            (banks["text_moe"], banks["vision_moe"]), dim=0
        )
    return released


@torch.inference_mode()
def _trace(model, requests):
    result = {}
    wanted = {}
    for label, (ids, values) in requests.items():
        direct = model(ids, use_cache=True, **values)
        result[f"{label}.prefill"] = direct.logits.cpu()
        token = direct.logits[:, -1:].argmax(-1)
        second = model(token, cache=direct.cache, use_cache=True)
        result[f"{label}.cached"] = second.logits.cpu()
        wanted[label] = [token.item(), second.logits[:, -1:].argmax(-1).item()]
    return result, wanted


def _clean_worker(source, packed, output, fmt):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.set_num_threads(1)
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt)
    model = load_checkpoint(packed, dtype=torch.float32)
    requests = _requests()
    traces, direct = _trace(model, requests)
    with torch.inference_mode():
        for label, (ids, values) in requests.items():
            if "pixel_values" in values:
                traces[f"{label}.image_features"] = model.get_image_features(
                    values["pixel_values"], values["image_grid_thw"],
                )
            if "pixel_values_videos" in values:
                traces[f"{label}.video_features"] = model.get_video_features(
                    values["pixel_values_videos"], values["video_grid_thw"],
                )
        ids, values = requests["mixed"]
        inactive = {**values, "moe_mm_token_type_ids": torch.zeros_like(ids)}
        traces["text_routing_control"] = model(ids, **inactive).logits.cpu()
        with pytest.raises(ValueError, match="MoE token types"):
            model(ids, **{**values, "moe_mm_token_type_ids": torch.ones_like(ids) * 3})
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=4))
    emitted = {label: [] for label in requests}
    for label, (ids, values) in requests.items():
        dispatcher.submit(label, ids[0].tolist(), max_new_tokens=2, processor_inputs=values or None)
    for _ in range(10):
        for label, token, done in dispatcher.step():
            emitted[label].append(token)
            assert done == (len(emitted[label]) == 2)
    assert emitted == direct
    half = load_checkpoint(packed, dtype=torch.bfloat16)
    for name in ("text_moe", "vision_moe"):
        full_bank = getattr(model.model.language_model.layers[1].mlp, name)
        half_bank = getattr(half.model.language_model.layers[1].mlp, name)
        assert half_bank.router.weight.dtype == half_bank.router.moe_statics.e_score_correction_bias.dtype == torch.float32
        assert torch.equal(half_bank.router.weight, full_bank.router.weight)
        assert torch.equal(half_bank.router.moe_statics.e_score_correction_bias, full_bank.router.moe_statics.e_score_correction_bias)
    SafeTensors.save(output, traces)


@pytest.mark.parametrize("fmt,flat", [("gemm", True), ("gptq_v2", False)])
def test_ernie_vl_pack_prefill_cache_and_dispatch(tmp_path, fmt, flat):
    from transformers.core_model_loading import revert_weight_conversion

    from gptqmodel.models.ports.native.ernie4_5_vl_moe.modeling_ernie4_5_vl_moe import (
        Ernie4_5_VLMoeForConditionalGeneration,
    )
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_ernie4_5_vl_moe_local_port import legacy_config
    from tests.test_standalone_beam import unpack_weights

    torch.manual_seed(735)
    config = _model_config()
    source_model = Ernie4_5_VLMoeForConditionalGeneration(config).eval()
    with torch.no_grad():
        for bank in (source_model.model.language_model.layers[1].mlp.text_moe,
                     source_model.model.language_model.layers[1].mlp.vision_moe):
            bank.router.moe_statics.e_score_correction_bias[0].copy_(torch.tensor([-0.01, 0.02, 0.006]))
            bank.router.weight.normal_(std=0.4)
            bank.experts.down_proj.normal_(std=0.15)
    source = tmp_path / "source"
    source.mkdir()
    state = source_model.state_dict()
    raw_config = config.to_dict()
    if flat:
        state = revert_weight_conversion(source_model, state)
        raw_config = legacy_config(config, "ernie4_5_moe_vl")
    state = _release_names(state)
    raw_config["auto_map"] = {"AutoModel": "untrusted.Model"}
    (source / "config.json").write_text(json.dumps(raw_config))
    SafeTensors.save(source / "model.safetensors", {name: value for name, value in state.items() if name != "lm_head.weight"})
    packed, output = tmp_path / "packed", tmp_path / "output.safetensors"
    subprocess.run([sys.executable, "-m", "tests.test_standalone_ernie45_vl", str(source), str(packed), str(output), fmt],
                   cwd=Path(__file__).resolve().parents[1], check=True, timeout=120)
    tensors = dict(checkpoint_tensors(packed))
    assert len([name for name in tensors if name.endswith(".qweight")]) == 32
    assert not any(name.startswith(("model.vision_tower.", "model.resampler_model.")) and name.endswith(".qweight")
                   for name in tensors)
    unpacked = unpack_weights(tensors, fmt, 16, torch.float32)
    state = _oracle_state(unpacked, source_model.state_dict())
    source_model.load_state_dict(state, strict=True)
    requests = _requests()
    expected, _ = _trace(source_model, requests)
    with torch.inference_mode():
        for label, (_, values) in requests.items():
            if "pixel_values" in values:
                expected[f"{label}.image_features"] = torch.cat(source_model.get_image_features(
                    values["pixel_values"], values["image_grid_thw"],
                ).pooler_output)
            if "pixel_values_videos" in values:
                expected[f"{label}.video_features"] = torch.cat(source_model.get_video_features(
                    values["pixel_values_videos"], values["video_grid_thw"],
                ).pooler_output)
        ids, values = requests["mixed"]
        expected["text_routing_control"] = source_model(ids, **{**values, "moe_mm_token_type_ids": torch.zeros_like(ids)}).logits
    with SafeTensors.load(output) as file:
        for name, reference in expected.items():
            candidate = file.torch(name)
            torch.testing.assert_close(candidate, reference, atol=2e-5, rtol=2e-4)
            if name.endswith(("prefill", "cached")):
                assert torch.equal(candidate.argmax(-1), reference.argmax(-1))
        assert (file.torch("mixed.prefill") - file.torch("text_routing_control")).abs().max().item() > 1e-4


def test_ernie_vl_release_layout_digest():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "ernie4_5_moe_vl", "moe_layer_end_index": [29, 28],
        "quantization_config": {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    shapes.pop("lm_head.weight")
    expected = "6dc70d2e03567ae13b03e202aac9cad4c42e0b0cb05dbba95e98cd13b7fc0282"
    assert len(shapes) == 11132 and len(projections) == 10564
    assert sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == expected


if __name__ == "__main__":
    _clean_worker(*sys.argv[1:])
