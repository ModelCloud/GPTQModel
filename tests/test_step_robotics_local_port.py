# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthetic parity and processor contracts for the Step3-VL-10B local port."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.step_robotics import StepRoboticsQModel
from gptqmodel.models.ports.runtime import DynamicCache, TokenizersBackend
from gptqmodel.models.ports.step_robotics import (
    Step3VL10BForCausalLM,
    Step3VLImageProcessor,
    Step3VLProcessor,
    StepRoboticsConfig,
    StepRoboticsVisionConfig,
)
from gptqmodel.models.ports.step_robotics.checkpoint import (
    step_robotics_checkpoint_key_for_load,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import GPTQConfig


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "step_robotics"
ARTIFACT_ROOT = Path(
    os.environ.get(
        "GPTQMODEL_CLEANROOM_ARTIFACTS",
        Path(__file__).resolve().parents[1] / ".test-artifacts" / "step_robotics",
    )
)


def _artifact(name: str) -> Path:
    path = ARTIFACT_ROOT / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _fixture_config() -> dict:
    return json.loads((FIXTURES / "config.json").read_text(encoding="utf-8"))


def _released_state() -> dict[str, torch.Tensor]:
    """Translate the frozen runtime wrapper keys to the released checkpoint schema."""

    state = load_file(str(FIXTURES / "weights.safetensors"))
    released = {}
    for name, tensor in state.items():
        if name.startswith("model.language_model."):
            name = "model." + name.removeprefix("model.language_model.")
        elif name.startswith("model.vision_model."):
            name = "vision_model." + name.removeprefix("model.vision_model.")
        elif name.startswith("model.vit_large_projector."):
            name = "vit_large_projector." + name.removeprefix("model.vit_large_projector.")
        released[name] = tensor
    return released


def _write_fixture_checkpoint(
    path: Path,
    *,
    auto_map: dict | None = None,
    missing: str | list[str] | None = None,
) -> None:
    payload = _fixture_config()
    payload.update(
        model_type="step_robotics",
        architectures=["StepVLForConditionalGeneration"],
        auto_map=auto_map or {"AutoConfig": "hostile.Config", "AutoModel": "hostile.Model"},
    )
    (path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    state = _released_state()
    if missing is not None:
        for key in (missing,) if isinstance(missing, str) else missing:
            state.pop(key)
    save_file(state, str(path / "model.safetensors"))


def _load_fixture_checkpoint(path: Path, *, dtype=torch.float32, **kwargs):
    loader = StepRoboticsQModel.loader
    config = loader.load_config(str(path))
    model, info = loader.load(
        str(path),
        config=config,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
        **kwargs,
    )
    model.eval()
    return model, info


def _assert_close(actual, expected, atol, rtol):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).abs()
    limit = atol + rtol * expected.float().abs()
    assert (error <= limit).all(), (error.max().item(), (error / limit).max().item())


def _fixture_inputs():
    return load_file(str(FIXTURES / "inputs.safetensors"))


def _expected():
    return load_file(str(FIXTURES / "expected.safetensors"))


def test_fixture_config_round_trips_and_marks_image_token():
    config = StepRoboticsConfig.load(str(FIXTURES))
    assert config.model_type == "step_robotics"
    assert config.image_token_id == 63
    assert config.text_config.hidden_size == 32
    assert config.text_config.layers_hidden == 2
    assert config.text_config.attn_heads == 4
    assert config.text_config.kv_heads == 2
    assert config.text_config.head_dim == 8
    assert config.text_config.intermediate_size == 64
    assert config.text_config.vocab == 64
    assert config.vision_config.hidden_size == 32
    assert config.vision_config.layers_hidden == 2
    assert config.vision_config.attn_heads == 2
    assert config.vision_config.image_size == 32
    assert config.vision_config.patch_size == 4
    assert config.projector_bias is False
    payload = config.to_dict()
    reloaded = StepRoboticsConfig.from_dict(payload)
    assert reloaded.to_dict() == payload


def test_fixture_replay_text_mixed_cache_and_generation():
    path = _artifact("fixture-replay")
    _write_fixture_checkpoint(path)
    model, info = _load_fixture_checkpoint(path)
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    assert set(model.state_dict()) == {
        step_robotics_checkpoint_key_for_load(name) for name in _released_state()
    }

    inputs = _fixture_inputs()
    expected = _expected()

    # Text-only prefill, append and cache.
    text_cache = DynamicCache()
    text_out = model(
        input_ids=inputs["text"],
        cache=text_cache,
        use_cache=True,
        return_dict=True,
    )
    _assert_close(text_out.logits, expected["text"], 2e-5, 2e-5)
    assert text_out.cache is text_cache
    assert text_cache.get_seq_length() == 4
    _assert_close(text_cache.layers[0].keys, expected["textk0"], 1e-5, 1e-5)
    _assert_close(text_cache.layers[0].values, expected["textv0"], 1e-5, 1e-5)
    sliced = model(
        input_ids=inputs["text"],
        use_cache=False,
        logits_to_keep=2,
    ).logits
    assert sliced.shape == (1, 2, 64)
    torch.testing.assert_close(sliced, text_out.logits[:, -2:], rtol=1e-5, atol=1e-5)

    next_token = torch.tensor([[5]], dtype=torch.long)
    text_next = model(input_ids=next_token, cache=text_cache, use_cache=True, return_dict=True)
    _assert_close(text_next.logits, expected["textnext"], 2e-5, 2e-5)
    _assert_close(text_cache.layers[0].keys, expected["textk1"], 1e-5, 1e-5)
    _assert_close(text_cache.layers[0].values, expected["textv1"], 1e-5, 1e-5)

    # Mixed prefill, append and cache.
    mixed_cache = DynamicCache()
    mixed_out = model(
        input_ids=inputs["ids"],
        pixel_values=inputs["pixel_values"],
        patch_pixel_values=inputs["patch_pixel_values"],
        num_patches=inputs["num_patches"],
        cache=mixed_cache,
        use_cache=True,
        return_dict=True,
    )
    _assert_close(mixed_out.logits, expected["mixed"], 2e-5, 2e-5)
    _assert_close(mixed_cache.layers[0].keys, expected["mixedk0"], 1e-5, 1e-5)
    _assert_close(mixed_cache.layers[0].values, expected["mixedv0"], 1e-5, 1e-5)

    mixed_next = model(input_ids=next_token, cache=mixed_cache, use_cache=True, return_dict=True)
    _assert_close(mixed_next.logits, expected["mixednext"], 2e-5, 2e-5)
    _assert_close(mixed_cache.layers[0].keys, expected["mixedk1"], 1e-5, 1e-5)
    _assert_match = torch.allclose(mixed_cache.layers[0].values, expected["mixedv1"], atol=1e-5, rtol=1e-5)
    assert _assert_match

    # Greedy generation with cache on and off.
    for use_cache in (True, False):
        generated = model.generate(
            input_ids=inputs["text"],
            attention_mask=torch.ones_like(inputs["text"]),
            pad_token_id=0,
            max_new_tokens=3,
            do_sample=False,
            use_cache=use_cache,
        )
        assert torch.equal(generated, expected["textTrue" if use_cache else "textFalse"])

        generated_mixed = model.generate(
            input_ids=inputs["ids"],
            attention_mask=torch.ones_like(inputs["ids"]),
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            num_patches=inputs["num_patches"],
            pad_token_id=0,
            max_new_tokens=3,
            do_sample=False,
            use_cache=use_cache,
        )
        assert torch.equal(generated_mixed, expected["mixedTrue" if use_cache else "mixedFalse"])


def test_hostile_auto_map_is_ignored_and_embedding_replacement_is_live():
    path = _artifact("hostile-auto-map")
    _write_fixture_checkpoint(
        path,
        auto_map={"AutoConfig": "hostile.MissingConfig", "AutoModel": "hostile.MissingModel"},
    )
    model, info = _load_fixture_checkpoint(path)
    assert not info["missing_keys"]

    old = model.get_input_embeddings()
    replacement = torch.nn.Embedding(old.weight.shape[0], old.weight.shape[1], padding_idx=old.padding_idx)
    with torch.no_grad():
        replacement.weight.copy_(old.weight + 0.25)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.model.language_model.token_embedding is replacement
    with torch.no_grad():
        direct = model(input_ids=torch.tensor([[1, 4, 7, 9]]), use_cache=False).logits
        bypass = model(
            input_ids=None,
            inputs_embeds=old(torch.tensor([[1, 4, 7, 9]])),
            use_cache=False,
        ).logits
    assert not torch.allclose(direct, bypass)


_TEXT_SAVE = (
    (".token_embedding.", ".embed_tokens."),
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.o_proj."),
    (".mlp.gate.", ".mlp.gate_proj."),
    (".mlp.up.", ".mlp.up_proj."),
    (".mlp.down.", ".mlp.down_proj."),
)

_VISION_BLOCK_SAVE = (
    (".input_layernorm.", ".ln_1."),
    (".post_attn_layernorm.", ".ln_2."),
    (".layer_scale_1.", ".ls_1."),
    (".layer_scale_2.", ".ls_2."),
    (".self_attn.fused_qkv.weight", ".attn.in_proj_weight"),
    (".self_attn.fused_qkv.bias", ".attn.in_proj_bias"),
    (".self_attn.out.", ".attn.out_proj."),
    (".mlp.up.", ".mlp.c_fc."),
    (".mlp.down.", ".mlp.c_proj."),
)

_VISION_SAVE = (
    (".patch_embedding.", ".conv1."),
    (".position_embedding", ".positional_embedding"),
    (".patch_layernorm.", ".ln_pre."),
    (".layers.", ".transformer.resblocks."),
    (".downsample.0.", ".vit_downsampler1."),
    (".downsample.1.", ".vit_downsampler2."),
)

def _replace_once(name: str, source: str, target: str) -> str:
    return name.replace(source, target, 1) if source in name else name


def _released_inventory_key(name: str) -> str:
    """Map a canonical runtime Step3-VL key back to the released spelling."""

    result = name
    if result.startswith("model.language_model.token_embedding."):
        return "model.embed_tokens." + result[
            len("model.language_model.token_embedding.") :
        ]
    if result.startswith("model.language_model.norm."):
        return "model.norm." + result[len("model.language_model.norm.") :]
    if result.startswith("model.language_model."):
        for source, target in _TEXT_SAVE:
            if source == ".token_embedding.":
                continue
            result = _replace_once(result, source, target)
        result = "model." + result[len("model.language_model.") :]
    elif result.startswith("model.vision_model."):
        for source, target in (*_VISION_BLOCK_SAVE, *_VISION_SAVE):
            result = _replace_once(result, source, target)
        result = "vision_model." + result[len("model.vision_model.") :]
    elif result.startswith("model.modality_projector."):
        result = "vit_large_projector." + result[
            len("model.modality_projector.") :
        ]
    return result


def test_full_released_inventory_matches_default_configuration():
    config = StepRoboticsConfig()
    assert config.image_token_id == 151679
    assert config.projector_bias is False
    assert config.text_config.vocab == 151936
    assert config.text_config.hidden_size == 4096
    assert config.text_config.layers_hidden == 36
    assert config.text_config.attn_heads == 32
    assert config.text_config.kv_heads == 8
    assert config.text_config.head_dim == 128
    assert config.text_config.intermediate_size == 12288
    assert config.text_config.max_position_embeddings == 65536
    assert config.text_config.rms_norm_eps == 1e-6
    assert config.text_config.bos_token_id == 151643
    assert set(config.eos_token_id) == {151643, 151645, 151679}
    assert config.vision_config.hidden_size == 1536
    assert config.vision_config.layers_hidden == 47
    assert config.vision_config.attn_heads == 16
    assert config.vision_config.num_channels == 3
    assert config.vision_config.image_size == 728
    assert config.vision_config.patch_size == 14
    assert config.to_dict()["eos_token_id"] == [151643, 151645, 151679]
    with pytest.raises(ValueError, match="width"):
        StepRoboticsVisionConfig(width=30, heads=4)

    with torch.device("meta"):
        model = Step3VL10BForCausalLM(config)
    dimensions = {
        _released_inventory_key(name): list(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    assert len(dimensions) == 1066
    assert hashlib.sha256(
        json.dumps(dict(sorted(dimensions.items()))).encode("utf-8")
    ).hexdigest() == "d6f67ec8d85c14b68e2f681d039a2cf2b08745e58dae9e5918969b40af8a3764"
    assert dimensions["model.embed_tokens.weight"] == [151936, 4096]
    assert dimensions["lm_head.weight"] == [151936, 4096]
    assert dimensions["model.layers.0.self_attn.k_proj.weight"] == [1024, 4096]
    assert dimensions["vision_model.conv1.weight"] == [1536, 3, 14, 14]
    assert dimensions["vision_model.positional_embedding"] == [2704, 1536]
    assert dimensions["vision_model.transformer.resblocks.0.attn.in_proj_weight"] == [
        4608,
        1536,
    ]
    assert dimensions["vision_model.transformer.resblocks.0.mlp.c_fc.weight"] == [
        8960,
        1536,
    ]
    assert dimensions["vision_model.vit_downsampler2.weight"] == [
        6144,
        3072,
        3,
        3,
    ]
    assert dimensions["vit_large_projector.weight"] == [4096, 6144]


def test_missing_parameters_are_initialized_without_disturbing_loaded_weights():
    path = _artifact("missing-parameters")
    missing = [
        "model.layers.0.mlp.down_proj.weight",
        "vision_model.transformer.resblocks.0.ls_1.gamma",
    ]
    _write_fixture_checkpoint(path, missing=missing)
    model, info = _load_fixture_checkpoint(path)
    expected_missing = {
        step_robotics_checkpoint_key_for_load(name) for name in missing
    }
    assert expected_missing <= set(info["missing_keys"])
    assert not info["unexpected_keys"]

    released = _released_state()
    state = model.state_dict()
    loaded_key = step_robotics_checkpoint_key_for_load(
        "model.layers.0.self_attn.q_proj.weight"
    )
    assert torch.equal(
        state[loaded_key],
        released["model.layers.0.self_attn.q_proj.weight"],
    )

    missing_down = state[
        step_robotics_checkpoint_key_for_load(
            "model.layers.0.mlp.down_proj.weight"
        )
    ]
    assert missing_down.shape == (32, 64)
    assert torch.isfinite(missing_down).all()
    assert missing_down.abs().sum() > 0

    missing_scale = state[
        step_robotics_checkpoint_key_for_load(
            "vision_model.transformer.resblocks.0.ls_1.gamma"
        )
    ]
    assert torch.equal(missing_scale, torch.full_like(missing_scale, 0.1))


def test_half_precision_sentinel_values_survive_loading():
    path = _artifact("half-precision-sentinels")
    state = _released_state()
    sentinels = {
        "model.layers.0.input_layernorm.weight": 0.5,
        "vision_model.ln_pre.bias": -0.25,
        "vision_model.transformer.resblocks.0.ls_1.gamma": 0.125,
        "vision_model.conv1.weight": 0.0625,
        "vit_large_projector.weight": 1.5,
    }
    for name, value in sentinels.items():
        state[name] = torch.full_like(state[name], value, dtype=torch.float16)
    payload = _fixture_config()
    payload.update(
        model_type="step_robotics",
        architectures=["StepVLForConditionalGeneration"],
    )
    (path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    save_file(state, str(path / "model.safetensors"))

    model, info = _load_fixture_checkpoint(path, dtype=torch.float16)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    runtime = model.state_dict()
    for released_key, value in sentinels.items():
        runtime_key = step_robotics_checkpoint_key_for_load(released_key)
        loaded = runtime[runtime_key]
        assert loaded.dtype == torch.float16
        assert torch.equal(loaded, torch.full_like(loaded, value))

    with torch.no_grad():
        logits = model(
            input_ids=torch.tensor([[1, 4, 7, 9]]),
            use_cache=False,
        ).logits
    assert logits.dtype == torch.float16
    assert torch.isfinite(logits).all()


def test_save_reload_round_trip_exports_canonical_checkpoint_keys():
    source = _artifact("save-reload")
    _write_fixture_checkpoint(source)
    model, _ = _load_fixture_checkpoint(source)
    saved = source / "saved"
    model.save(saved)
    saved_state = load_file(str(saved / "model.safetensors"))
    assert "model.language_model.layers.0.self_attn.q.weight" in saved_state
    assert "model.vision_model.layers.0.self_attn.fused_qkv.weight" in saved_state
    assert "model.modality_projector.weight" in saved_state
    assert "model.layers.0.self_attn.q_proj.weight" not in saved_state

    reloaded, info = _load_fixture_checkpoint(saved)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    direct = Step3VL10BForCausalLM.load(
        saved, dtype=torch.float32, attn_implementation="eager"
    )
    assert set(direct.state_dict()) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], tensor), name

    inputs = _fixture_inputs()
    expected = _expected()
    _assert_close(
        reloaded(
            input_ids=inputs["text"],
            use_cache=False,
            return_dict=True,
        ).logits,
        expected["text"],
        2e-5,
        2e-5,
    )
    _assert_close(
        reloaded(
            input_ids=inputs["ids"],
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            num_patches=inputs["num_patches"],
            use_cache=False,
            return_dict=True,
        ).logits,
        expected["mixed"],
        2e-5,
        2e-5,
    )


def test_visual_embedding_order_validation_and_inputs_embeds_bypass():
    path = _artifact("visual-contract")
    _write_fixture_checkpoint(path)
    model, _ = _load_fixture_checkpoint(path)
    inputs = _fixture_inputs()

    text_ids = inputs["text"]
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(text_ids)
        plain = model(inputs_embeds=embeddings, use_cache=False).logits
        direct = model(input_ids=text_ids, use_cache=False).logits
        bypass = model(
            inputs_embeds=embeddings,
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            num_patches=inputs["num_patches"],
            use_cache=False,
        ).logits
    assert torch.equal(plain, direct)
    assert torch.equal(plain, bypass)

    no_image_ids = torch.tensor([[1, 63, 7, 9]])
    with torch.no_grad():
        no_image = model(input_ids=no_image_ids, use_cache=False).logits
        no_image_embeds = model(
            inputs_embeds=model.get_input_embeddings()(no_image_ids),
            use_cache=False,
        ).logits
    assert torch.equal(no_image, no_image_embeds)

    with pytest.raises(ValueError, match="image token count"):
        model(
            input_ids=torch.tensor([[1, 63, 63, 63, 63, 63, 7]]),
            pixel_values=inputs["pixel_values"],
            num_patches=torch.tensor([0]),
            use_cache=False,
        )
    with pytest.raises(ValueError, match="num_patches must contain one entry per global image"):
        model(
            input_ids=inputs["ids"],
            pixel_values=inputs["pixel_values"][:1],
            num_patches=torch.tensor([0, 0]),
            use_cache=False,
        )
    with pytest.raises(ValueError, match="patch_pixel_values batch does not match num_patches"):
        model(
            input_ids=inputs["ids"],
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            num_patches=torch.tensor([2]),
            use_cache=False,
        )
    with pytest.raises(ValueError, match="num_patches is required"):
        model(
            input_ids=inputs["ids"],
            pixel_values=inputs["pixel_values"],
            patch_pixel_values=inputs["patch_pixel_values"],
            use_cache=False,
        )

    torch.manual_seed(17)
    global_pixels = torch.randn(2, 3, 32, 32)
    crop_pixels = torch.randn(3, 3, 16, 16)
    patch_counts = torch.tensor([1, 2])
    # Each 32x32 global image yields 4 features; each 16x16 crop yields 1.
    ids = torch.tensor([[1] + [63] * 5 + [2] + [63] * 6 + [3]])
    with torch.no_grad():
        global_features = model.model.modality_projector(
            model.model.vision_model(global_pixels)
        )
        crop_features = model.model.modality_projector(
            model.model.vision_model(crop_pixels)
        )
        ordered = torch.cat(
            [
                crop_features[0].reshape(-1, 32),
                global_features[0],
                crop_features[1:3].reshape(-1, 32),
                global_features[1],
            ],
            dim=0,
        )
        embeddings = model.get_input_embeddings()(ids).masked_scatter(
            ids.eq(63).unsqueeze(-1), ordered
        )
        expected = model(inputs_embeds=embeddings, use_cache=False).logits
        actual = model(
            input_ids=ids,
            pixel_values=global_pixels,
            patch_pixel_values=crop_pixels,
            num_patches=patch_counts,
            use_cache=False,
            return_dict=True,
        ).logits
    assert torch.equal(actual, expected)


def test_beam_prefill_repeats_entire_multi_image_prompt():
    path = _artifact("beam-prefill")
    _write_fixture_checkpoint(path)
    model, _ = _load_fixture_checkpoint(path)
    image_token_id = model.config.image_token_id
    fixture = _fixture_inputs()
    pixels = fixture["pixel_values"]
    crops = fixture["patch_pixel_values"]
    inputs = {
        "input_ids": torch.tensor([[1, *([image_token_id] * 5), 7, *([image_token_id] * 6), 9]]),
        "pixel_values": torch.cat((pixels, -pixels)),
        "patch_pixel_values": torch.cat((crops, -crops, crops * 0.5)),
        "num_patches": torch.tensor([1, 2]),
    }
    with torch.inference_mode():
        expected = model(**inputs, logits_to_keep=1).logits[:, 0]
        output = model.generate(
            **inputs, num_beams=2, max_new_tokens=1, pad_token_id=0,
            return_dict_in_generate=True, output_logits=True,
        )
    torch.testing.assert_close(output.logits[0], expected.expand(2, -1))


def _black_image(width: int, height: int) -> Image.Image:
    return Image.new("RGB", (width, height), (0, 0, 0))


def _synthetic_tokenizer() -> TokenizersBackend:
    special = [
        "<pad>",
        "<s>",
        "</s>",
        "<unk>",
        "<im_patch>",
        "<patch_start>",
        "<patch_end>",
        "<patch_newline>",
        "<im_start>",
        "<im_end>",
        "hello",
        "world",
    ]
    vocab = {token: index for index, token in enumerate(special)}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<im_patch>", "<patch_start>", "<patch_end>", "<patch_newline>", "<im_start>", "<im_end>"]}
    )
    return tokenizer


def test_processor_fixture_geometry_and_token_expansion():
    processor = Step3VLProcessor(
        image_processor=Step3VLImageProcessor(),
        tokenizer=_synthetic_tokenizer(),
    )
    rows = json.loads((FIXTURES / "processor.json").read_text(encoding="utf-8"))
    for input_size, global_size, crop_count, newline_mask in rows:
        image = _black_image(*input_size)
        out = processor(
            images=[image],
            text=["hello <im_patch> world"],
            return_tensors="pt",
        )
        assert tuple(out["num_patches"].tolist()) == (crop_count,)
        assert out["pixel_values"].shape == (1, 3, 728, 728)
        if crop_count:
            assert out["patch_pixel_values"].shape == (crop_count, 3, 504, 504)
            assert out["patch_newline_mask"].tolist() == newline_mask
        else:
            assert "patch_pixel_values" not in out
            assert "patch_newline_mask" not in out

        ids = out["input_ids"][0].tolist()
        im_patch = processor.tokenizer.convert_tokens_to_ids("<im_patch>")
        assert ids.count(im_patch) == crop_count * 81 + 169
        assert ids.count(processor.tokenizer.convert_tokens_to_ids("<patch_start>")) == crop_count
        assert ids.count(processor.tokenizer.convert_tokens_to_ids("<patch_end>")) == crop_count
        expected_newlines = 0 if newline_mask is None else sum(newline_mask)
        assert ids.count(processor.tokenizer.convert_tokens_to_ids("<patch_newline>")) == expected_newlines
        assert ids.count(processor.tokenizer.convert_tokens_to_ids("<im_start>")) == 1
        assert ids.count(processor.tokenizer.convert_tokens_to_ids("<im_end>")) == 1

    # Text-only behavior and placeholder mismatch rejection.
    text_out = processor(text="hello world", return_tensors="pt")
    assert "pixel_values" not in text_out
    assert text_out["input_ids"].shape[0] == 1
    with pytest.raises(ValueError):
        processor(images=[_black_image(16, 16)], text=["hello world"], return_tensors="pt")
    with pytest.raises(ValueError):
        processor(images=[_black_image(16, 16)], text=["<im_patch><im_patch>"], return_tensors="pt")


def test_processor_preserves_text_order_and_pads_multimodal_batches():
    processor = Step3VLProcessor(
        image_processor=Step3VLImageProcessor(),
        tokenizer=_synthetic_tokenizer(),
    )
    tokenizer = processor.tokenizer
    image_token = tokenizer.convert_tokens_to_ids("<im_patch>")
    im_start = tokenizer.convert_tokens_to_ids("<im_start>")
    im_end = tokenizer.convert_tokens_to_ids("<im_end>")
    hello = tokenizer.convert_tokens_to_ids("hello")
    world = tokenizer.convert_tokens_to_ids("world")
    expansion = [im_start, *([image_token] * 169), im_end]

    image = _black_image(320, 240)
    out = processor(
        images=[image],
        text=["hello <im_patch> world"],
        return_tensors="pt",
    )
    assert out["input_ids"][0].tolist() == [hello, *expansion, world]

    out = processor(
        images=[image, image],
        text=["<im_patch> hello <im_patch>"],
        return_tensors="pt",
    )
    assert out["input_ids"][0].tolist() == [*expansion, hello, *expansion]

    texts = ["<im_patch>", "hello <im_patch>"]
    padded = processor(
        images=[image, image],
        text=texts,
        padding=True,
        return_tensors="pt",
    )
    assert padded["input_ids"].shape == (2, 172)
    assert padded["attention_mask"].sum(dim=-1).tolist() == [171, 172]
    assert padded["input_ids"][0, -1].item() == tokenizer.pad_token_id

    mixed_batch = processor(
        images=[image],
        text=["<im_patch>", "hello world"],
        padding=True,
        return_tensors="pt",
    )
    assert mixed_batch["attention_mask"].sum(dim=-1).tolist() == [171, 2]

    padded = processor(
        images=[image, image],
        text=texts,
        padding="max_length",
        max_length=180,
        return_tensors="pt",
    )
    assert padded["input_ids"].shape == (2, 180)
    assert padded["attention_mask"].sum(dim=-1).tolist() == [171, 172]


def test_processor_padding_and_truncation_keep_image_tokens():
    processor = Step3VLProcessor(tokenizer=_synthetic_tokenizer())
    image = _black_image(64, 64)
    inputs = {"images": [image], "text": "hello <im_patch> world"}
    full = processor(**inputs)["input_ids"][0]
    padded = processor(**inputs, padding="max_length", max_length=32, truncation=False)
    assert padded["input_ids"] == [full]

    truncated = processor(**inputs, truncation=True, max_length=len(full) - 1)
    assert truncated["input_ids"] == [full[:-1]]
    with pytest.raises(ValueError, match="Truncation would remove image tokens"):
        processor(**inputs, truncation=True, max_length=32)

    left_padded = processor(
        **inputs, padding="max_length", padding_side="left", max_length=len(full) + 1
    )
    assert left_padded["input_ids"] == [[processor.tokenizer.pad_token_id, *full]]
    assert left_padded["attention_mask"] == [[0, *([1] * len(full))]]


def test_image_processor_accepts_encoded_bytes_and_respects_rgb_conversion():
    processor = Step3VLImageProcessor(image_size=16)
    image = Image.new("L", (16, 16), 123)
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    expected = processor(image.convert("RGB"))["pixel_values"]
    assert torch.equal(processor(encoded.getvalue())["pixel_values"], expected)

    processor = Step3VLImageProcessor(image_size=16, do_convert_rgb=False)
    assert torch.equal(processor(image.convert("RGB"))["pixel_values"], expected)
    with pytest.raises(ValueError, match="RGB"):
        processor(image)


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_accepts_cropped_processor_output(use_cache):
    config = StepRoboticsConfig.from_dict(_fixture_config())
    tokenizer = _synthetic_tokenizer()
    config.image_token_id = tokenizer.convert_tokens_to_ids("<im_patch>")
    processor = Step3VLProcessor(
        tokenizer=tokenizer,
        image_processor=Step3VLImageProcessor(image_size=208, patch_size=144),
    )
    batch = processor(
        images=_black_image(160, 390), text="hello <im_patch> world", return_tensors="pt"
    )
    assert batch["num_patches"].tolist() == [3]
    assert batch["patch_newline_mask"].tolist() == [True, True, False]
    model = Step3VL10BForCausalLM(config).eval()
    generation = {
        "max_new_tokens": 2,
        "min_new_tokens": 2,
        "use_cache": use_cache,
        "pad_token_id": tokenizer.pad_token_id,
        "suppress_tokens": [config.image_token_id],
    }
    with torch.inference_mode():
        expected = model.generate(
            **{name: value for name, value in batch.items() if name != "patch_newline_mask"},
            **generation,
        )
        actual = model.generate(**batch, **generation)
    assert actual.shape[-1] == batch["input_ids"].shape[-1] + 2
    assert torch.equal(actual, expected)


def test_processor_load_preserves_tokenizer_and_template():
    path = _artifact("processor-checkpoint")
    tokenizer = _synthetic_tokenizer()
    tokenizer.chat_template = "TOKENIZER_TEMPLATE"
    tokenizer.save(dst=path)
    StepRoboticsConfig.load(str(FIXTURES)).save(path)

    processor = Step3VLProcessor.load(path, auth="fixture-credential")
    assert processor.chat_template == "TOKENIZER_TEMPLATE"
    assert processor.tokenizer.chat_template == "TOKENIZER_TEMPLATE"
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<im_patch>")
    assert image_token_id == processor.image_token_id

    processor.image_processor = Step3VLImageProcessor(
        image_size=128, patch_size=64, image_mean=(0.5, 0.5, 0.5), do_convert_rgb=False,
    )
    image = _black_image(160, 390)
    expected = processor(image, text="<im_patch>")
    saved = path / "saved"
    processor.save(saved)
    reloaded = Step3VLProcessor.load(saved)
    actual = reloaded(image, text="<im_patch>")
    assert torch.equal(actual["pixel_values"], expected["pixel_values"])
    assert torch.equal(actual["patch_pixel_values"], expected["patch_pixel_values"])
    assert not reloaded.image_processor.do_convert_rgb
    assert reloaded.chat_template == "TOKENIZER_TEMPLATE"
    assert reloaded.tokenizer.chat_template == "TOKENIZER_TEMPLATE"
    assert (
        reloaded.tokenizer.convert_tokens_to_ids("<im_patch>")
        == image_token_id
    )


def test_tiny_gptq_calibration_pack_save_reload_and_generation():
    root = _artifact("gptq-round-trip")
    source = root / "source"
    source.mkdir()
    payload = _fixture_config()
    payload.update(
        model_type="step_robotics",
        architectures=["StepVLForConditionalGeneration"],
    )
    (source / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    save_file(_released_state(), str(source / "model.safetensors"))
    processor = Step3VLProcessor(
        tokenizer=_synthetic_tokenizer(),
        image_processor=Step3VLImageProcessor(image_mean=(0.5, 0.5, 0.5)),
        chat_template="STEP_ROBOTICS_TEMPLATE",
    )
    processor.save(source)

    quantize_config = GPTQConfig(
        bits=4,
        group_size=16,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        fallback=None,
    )
    model = GPTQModel.load(
        str(source),
        quantization=quantize_config,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.TORCH,
        attn=EagerAttn(),
    )
    assert type(model.model) is Step3VL10BForCausalLM
    assert isinstance(model.processor, Step3VLProcessor)
    assert model.processor.chat_template == "STEP_ROBOTICS_TEMPLATE"
    assert model.processor.image_processor.image_mean == (0.5, 0.5, 0.5)

    expected_owners = {
        f"model.language_model.layers.{layer}.self_attn.{projection}"
        for layer in range(2)
        for projection in ("q", "k", "v", "out")
    } | {
        f"model.language_model.layers.{layer}.mlp.{projection}"
        for layer in range(2)
        for projection in ("gate", "up", "down")
    }
    before = model.model.state_dict()
    excluded = {
        name: tensor.detach().clone()
        for name, tensor in before.items()
        if not any(
            name == owner or name.startswith(f"{owner}.")
            for owner in expected_owners
        )
    }
    calibration = [
        {
            "input_ids": [1, 4, 7, 9],
            "attention_mask": [1, 1, 1, 1],
        }
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, min_length=1, batch_size=1),
        backend=BACKEND.TORCH,
    )
    packed = {
        name: module
        for name, module in model.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected_owners
    assert {type(module) for module in packed.values()} == {TorchLinear}
    after = model.model.state_dict()
    for name, expected in excluded.items():
        assert name in after, name
        assert torch.equal(after[name], expected), name
    assert not any(
        "vision_model" in owner
        or "modality_projector" in owner
        or "lm_head" in owner
        or "token_embedding" in owner
        for owner in expected_owners
    )

    destination = root / "output"
    model.save(str(destination))
    shards = sorted(destination.glob("*.safetensors"))
    assert shards
    saved = {}
    for shard in shards:
        saved.update(load_file(str(shard)))
    assert "model.vision_model.patch_embedding.weight" in saved
    assert "model.modality_projector.weight" in saved
    assert "model.language_model.token_embedding.weight" in saved
    assert "model.language_model.layers.0.self_attn.q.qweight" in saved
    assert "model.layers.0.self_attn.q_proj.qweight" not in saved
    assert "lm_head.weight" in saved

    reloaded = GPTQModel.load(
        str(destination),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    assert isinstance(reloaded.processor, Step3VLProcessor)
    assert reloaded.processor.chat_template == "STEP_ROBOTICS_TEMPLATE"
    assert reloaded.processor.image_processor.image_mean == (0.5, 0.5, 0.5)
    reloaded_packed = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(reloaded_packed) == expected_owners
    assert {type(module) for module in reloaded_packed.values()} == {TorchLinear}
    for name, expected in excluded.items():
        assert torch.equal(reloaded.model.state_dict()[name], expected), name

    inputs = _fixture_inputs()
    with torch.inference_mode():
        before_logits = model.model(
            input_ids=inputs["text"], use_cache=False
        ).logits
        after_logits = reloaded.model(
            input_ids=inputs["text"], use_cache=False
        ).logits
        # Packing caches quantization metadata on the in-process modules; a
        # reloaded module computes the same packed weights through a fresh
        # dequantization path, so FP16 accumulation differs slightly.
        torch.testing.assert_close(after_logits, before_logits, rtol=2e-3, atol=2e-3)
        assert torch.isfinite(after_logits).all()

        text_ids = inputs["text"]
        cached = reloaded.model.generate(
            input_ids=text_ids,
            attention_mask=torch.ones_like(text_ids),
            pad_token_id=0,
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
        )
        uncached = reloaded.model.generate(
            input_ids=text_ids,
            attention_mask=torch.ones_like(text_ids),
            pad_token_id=0,
            max_new_tokens=3,
            do_sample=False,
            use_cache=False,
        )
        assert torch.equal(cached, uncached)

        mixed_ids = inputs["ids"]
        multimodal_kwargs = {
            "pixel_values": inputs["pixel_values"],
            "patch_pixel_values": inputs["patch_pixel_values"],
            "num_patches": inputs["num_patches"],
        }
        cached = reloaded.model.generate(
            input_ids=mixed_ids,
            attention_mask=torch.ones_like(mixed_ids),
            pad_token_id=0,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            **multimodal_kwargs,
        )
        uncached = reloaded.model.generate(
            input_ids=mixed_ids,
            attention_mask=torch.ones_like(mixed_ids),
            pad_token_id=0,
            max_new_tokens=2,
            do_sample=False,
            use_cache=False,
            **multimodal_kwargs,
        )
        assert torch.equal(cached, uncached)


def test_port_imports_and_runs_without_transformers():
    script = r"""
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

import torch
from gptqmodel.models.ports.step_robotics import (
    Step3VL10BForCausalLM,
    StepRoboticsConfig,
    StepRoboticsTextConfig,
    StepRoboticsVisionConfig,
)

config = StepRoboticsConfig(
    text_config=StepRoboticsTextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    ),
    vision_config=StepRoboticsVisionConfig(
        width=8,
        layers=1,
        heads=2,
        image_size=32,
        patch_size=4,
    ),
    image_token_id=7,
    projector_bias=False,
)
model = Step3VL10BForCausalLM(config).eval()
with torch.inference_mode():
    logits = model(
        input_ids=torch.tensor([[1, 7, 7, 7, 7, 2]]),
        pixel_values=torch.randn(1, 3, 32, 32),
        use_cache=False,
    ).logits
assert logits.shape == (1, 6, 32)
assert torch.isfinite(logits).all()
assert not any(
    name == "transformers" or name.startswith("transformers.")
    for name in sys.modules
)
print("STEP_ROBOTICS_WITHOUT_TRANSFORMERS_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, "-P", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "STEP_ROBOTICS_WITHOUT_TRANSFORMERS_OK" in result.stdout


def test_nested_images_must_match_each_prompt():
    processor = Step3VLProcessor(tokenizer=_synthetic_tokenizer())
    image = _black_image(64, 64)
    texts = ["hello", "<im_patch>"]
    expected = processor(images=[image], text=texts, padding=True)
    grouped = processor(images=[[], [image]], text=texts, padding=True)
    assert grouped["input_ids"] == expected["input_ids"]
    torch.testing.assert_close(grouped["pixel_values"], expected["pixel_values"])

    with pytest.raises(ValueError, match="image group"):
        processor(images=[[image], []], text=texts, padding=True)


@torch.inference_mode()
def test_complete_image_groups_per_prompt():
    path = _artifact("image-groups")
    _write_fixture_checkpoint(path)
    model, _ = _load_fixture_checkpoint(path)
    pixels = _fixture_inputs()["pixel_values"][:1]
    token = model.config.image_token_id
    ids = torch.tensor([[1, token, token, token, token], [1] * 5])
    assert model(input_ids=ids, pixel_values=pixels, use_cache=False).logits.isfinite().all()
    ids[0, 4], ids[1, 1] = 1, token
    with pytest.raises(ValueError, match="complete image groups"):
        model(input_ids=ids, pixel_values=pixels, use_cache=False)
