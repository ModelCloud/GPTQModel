# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box Step-3.7-Flash qualification against the frozen tiny fixture."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel, RemoteCodeConfig
from gptqmodel.models.definitions.step3p7 import Step3p7QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.native.auto import NativeTokenizer
from gptqmodel.models.ports.runtime import StaticCache, TokenizersBackend
from gptqmodel.models.ports.step3p7.configuration_step3p7 import (
    Step3p7Config,
)
from gptqmodel.models.ports.step3p7.modeling_step3p7 import (
    Step3p7ForConditionalGeneration,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import (
    AWQConfig,
    CalibrationConfig,
    GPTQConfig,
)
from gptqmodel.utils.loading import load_model_config


FIXTURES = Path(__file__).parent / "fixtures/cleanroom/step3p7"
CONFIG = json.loads((FIXTURES / "config.json").read_text())
RELEASED_CONFIG = json.loads((FIXTURES / "released_config.json").read_text())
RELEASE = json.loads((FIXTURES / "release.json").read_text())
CASES = load_file(str(FIXTURES / "cases.safetensors"))

ATOL = 1e-5
RTOL = 1e-5


def _checkpoint_dir(tmp_path: Path, *, tokenizer: bool = False) -> Path:
    source = tmp_path / "checkpoint"
    source.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "config.json", source / "config.json")
    shutil.copy(FIXTURES / "weights.safetensors", source / "model.safetensors")
    if tokenizer:
        write_tokenizer(source)
    return source


def write_tokenizer(path: Path) -> None:
    vocab = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<im_start>": 3,
        "<im_end>": 4,
        "<patch_start>": 5,
        "<patch_end>": 6,
        "<patch_newline>": 7,
        **{f"w{i}": i + 5 for i in range(3, 57)},
        "<im_patch>": 63,
    }
    tokenizer = Tokenizer(
        WordLevel(vocab, unk_token="<pad>")
    )
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<pad>",
        additional_special_tokens=[
            "<im_start>",
            "<im_end>",
            "<patch_start>",
            "<patch_end>",
            "<patch_newline>",
            "<im_patch>",
        ],
    ).save_pretrained(path)


def tiny_model(tmp_path: Path):
    source = _checkpoint_dir(tmp_path)
    model, info = Step3p7QModel.loader.load(
        source,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    model.eval()
    return model


def _assert_finite_close(actual, expected, *, atol=ATOL, rtol=RTOL):
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_config_fixture_and_released_normalization_roundtrips():
    tiny = Step3p7Config.load(FIXTURES)
    assert tiny.model_type == "step3p7"
    assert tiny.image_token_id == 63
    assert tiny.image_token_len == 4
    assert tiny.patch_token_len == 1
    assert tiny.projector_bias is False
    assert tiny.use_im_start_end is True
    assert tiny.vision_select_layer == -1

    text = tiny.text_config
    assert text.model_type == "step3p5"
    assert text.vocab == 64
    assert text.layers_hidden == 2
    assert text.attention_heads == 4
    assert text.key_value_heads == 2
    assert text.head_dim == 8
    assert text.sliding_attention_heads == 6
    assert text.sliding_attention_key_value_heads == 2
    assert text.sliding_attention_head_dim == 8
    assert text.sliding_window == 4
    assert text.moe_layers == (1,)
    assert text.experts == 4
    assert text.experts_per_token == 2
    assert text.share_expert_dim == 16
    assert text.moe_intermediate_size == 16
    assert text.swiglu_limits == [0.0, 0.0]
    assert text.swiglu_limits_shared == [0.0, 0.0]
    assert text.attention_other_setting == {
        "attention_type": "sliding_attention",
        "num_attention_heads": 6,
        "num_attention_groups": 2,
        "head_dim": 8,
    }
    assert text.attention_bias is False
    assert text.mlp_bias is False
    assert text.pad_token_id == 1
    assert text.use_cache is True
    assert text.attention_dropout == 0.0
    assert text.use_head_wise_attn_gate is True
    assert text.initializer_range == 0.02
    assert text.rope_parameters["full_attention"]["rope_type"] == "llama3"
    assert text.rope_parameters["full_attention"]["rope_theta"] == 5_000_000.0
    assert text.rope_parameters["full_attention"]["partial_rotary_factor"] == 0.5
    assert text.rope_parameters["sliding_attention"]["rope_type"] == "default"
    assert text.rope_parameters["sliding_attention"]["rope_theta"] == 10_000.0
    assert text.rope_parameters["sliding_attention"]["partial_rotary_factor"] == 1.0

    vision = tiny.vision_config
    assert vision.model_type == "step3p5_vision"
    assert vision.hidden_size == 32
    assert vision.layers_hidden == 1
    assert vision.attention_heads == 4
    assert vision.image_size == 56
    assert vision.patch_size == 7
    assert vision.mlp_ratio == 2.0
    assert vision.intermediate_size == 64
    assert vision.layer_scale_init_value == 0.1
    assert vision.layer_norm_eps == 1e-5
    assert vision.attention_dropout == 0.0
    assert vision.use_cls_token is False
    assert vision.use_ln_post is False
    assert vision.use_ln_pre is True
    assert vision.rope_theta == 10_000.0
    assert vision.rope_type == "axial"

    restored = Step3p7Config.from_dict(tiny.to_dict())
    assert restored.text_config.rope_parameters == text.rope_parameters
    assert restored.text_config.attention_other_setting == text.attention_other_setting
    assert restored.text_config.swiglu_limits == text.swiglu_limits
    assert restored.text_config.swiglu_limits_shared == text.swiglu_limits_shared
    assert restored.vision_config.model_type == "step3p5_vision"
    assert restored.vision_config.mlp_ratio == 2.0
    assert restored.use_im_start_end is True

    released = Step3p7Config.from_dict(RELEASED_CONFIG)
    assert released.model_type == "step3p7"
    assert released.image_token_id == 128001
    assert released.image_token_len == 169
    assert released.patch_token_len == 81
    assert released.vision_config.model_type == "perception_encoder"
    assert released.vision_config.hidden_size == 1536
    assert released.vision_config.layers_hidden == 47
    assert released.vision_config.attention_heads == 16
    assert released.vision_config.image_size == 728
    assert released.vision_config.patch_size == 14
    assert released.vision_config.mlp_ratio == 8960 / 1536
    assert math.floor(released.vision_config.hidden_size * released.vision_config.mlp_ratio) == 8960
    text = released.text_config
    assert text.model_type == "step3p5"
    assert text.vocab == 128896
    assert text.max_seq_len == 262144
    assert text.max_position_embeddings == 262144
    assert text.layers_hidden == 45
    assert text.nextn_predict_layers == 3
    assert text.attention_heads == 64
    assert text.key_value_heads == 8
    assert text.head_dim == 128
    assert text.sliding_attention_heads == 96
    assert text.sliding_attention_key_value_heads == 8
    assert text.sliding_attention_head_dim == 128
    assert text.sliding_window == 512
    assert text.experts == 288
    assert text.experts_per_token == 8
    assert text.moe_layers == tuple(range(3, 45))
    assert len(text.layer_types) == 48
    assert len(text.rope_theta) == 48
    assert len(text.partial_rotary_factors) == 48
    assert len(text.swiglu_limits) == 48
    assert len(text.swiglu_limits_shared) == 48
    assert text.swiglu_limits[43:46] == [7.0, 7.0, 0.0]
    assert text.swiglu_limits_shared[43:46] == [16.0, 16.0, 0.0]
    assert text.rope_parameters["full_attention"] == {
        "rope_type": "llama3",
        "factor": 2.0,
        "original_max_position_embeddings": 131072,
        "low_freq_factor": 1.0,
        "high_freq_factor": 32.0,
        "rope_theta": 5_000_000.0,
        "partial_rotary_factor": 0.5,
    }
    assert text.rope_theta[43] == 10_000.0
    assert text.partial_rotary_factors[44] == 0.5
    restored_released = Step3p7Config.from_dict(released.to_dict())
    assert restored_released.vision_config.model_type == "perception_encoder"
    assert restored_released.text_config.layer_types == text.layer_types
    assert restored_released.text_config.rope_theta == text.rope_theta
    assert restored_released.text_config.partial_rotary_factors == text.partial_rotary_factors
    assert restored_released.text_config.swiglu_limits == text.swiglu_limits
    assert restored_released.text_config.swiglu_limits_shared == text.swiglu_limits_shared
    assert restored_released.text_config.moe_layers == text.moe_layers
    assert restored_released.text_config.rope_parameters == text.rope_parameters


def test_generic_defaults():
    config = Step3p7Config()
    assert config.image_token_id == 151679
    assert config.image_token_len == 169
    assert config.patch_token_len == 81
    assert config.projector_bias is False
    assert config.use_im_start_end is True
    assert config.tie_word_embeddings is False
    text = config.text_config
    assert text.vocab == 128815
    assert text.max_seq_len == 128000
    assert text.max_position_embeddings == 128000
    assert text.rms_norm_eps == 1e-5
    assert text.pad_token_id == 1
    assert text.tie_word_embeddings is False
    assert text.attention_dropout == 0.0
    assert text.use_cache is True
    assert text.use_head_wise_attn_gate is True
    assert text.initializer_range == 0.02
    assert text.attention_bias is False
    assert text.mlp_bias is False
    vision = config.vision_config
    assert vision.model_type == "step3p5_vision"
    assert vision.hidden_size == 1536
    assert vision.layers_hidden == 47
    assert vision.attention_heads == 16
    assert vision.image_size == 728
    assert vision.patch_size == 14
    assert vision.layer_scale_init_value == 0.1
    assert vision.layer_norm_eps == 1e-5
    assert vision.attention_dropout == 0.0
    assert vision.use_ln_pre is True
    assert vision.use_ln_post is False
    assert math.floor(vision.hidden_size * vision.mlp_ratio) == 8960


def test_step3p7_port_is_independent_of_step3p5_implementation_classes():
    import gptqmodel.models.ports.step3p7.configuration_step3p7 as config_module
    import gptqmodel.models.ports.step3p7.configuration_text_step3p7 as text_config_module
    import gptqmodel.models.ports.step3p7.modeling_step3p7 as modeling_module

    for module in (config_module, modeling_module, text_config_module):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "step3p5.modeling_step3p5" not in source
        assert "step3p5.configuration_step3p5" not in source
    for name in (
        "Step3p7RMSNorm",
        "Step3p7RotaryEmbedding",
        "Step3p7MLP",
        "Step3p7Experts",
        "Step3p7Router",
        "Step3p7MoE",
        "Step3p7Attention",
    ):
        cls = getattr(modeling_module, name)
        assert all(
            not base.__module__.startswith("gptqmodel.models.ports.step3p5")
            for base in cls.__mro__
        )
    assert all(
        not base.__module__.startswith("gptqmodel.models.ports.step3p5")
        for base in config_module.Step3p7TextConfig.__mro__
    )


def test_nested_overrides_keep_unspecified_defaults():
    config = Step3p7Config.from_dict(
        {
            "model_type": "step3p7",
            "text_config": {"vocab_size": 100, "pad_token_id": 7},
            "vision_config": {"width": 64, "layers": 2, "heads": 4, "image_size": 28, "patch_size": 7},
        }
    )
    assert config.text_config.vocab == 100
    assert config.text_config.pad_token_id == 7
    assert config.text_config.hidden_size == 4096
    assert config.vision_config.hidden_size == 64
    assert config.vision_config.layers_hidden == 2
    assert config.vision_config.attention_heads == 4
    assert config.vision_config.mlp_ratio == 8960 / 1536
    assert math.floor(config.vision_config.hidden_size * config.vision_config.mlp_ratio) == 373


def test_model_load_maps_fixture_names_to_canonical_layout(tmp_path):
    model = tiny_model(tmp_path)
    assert isinstance(model, Step3p7ForConditionalGeneration)
    state = model.state_dict()
    for expected in (
        "model.language_model.token_embedding.weight",
        "model.language_model.layers.0.self_attn.q.weight",
        "model.language_model.layers.0.self_attn.k.weight",
        "model.language_model.layers.0.self_attn.v.weight",
        "model.language_model.layers.0.self_attn.out.weight",
        "model.language_model.layers.0.self_attn.gate.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.1.mlp.router.weight",
        "model.language_model.layers.1.mlp.router_bias",
        "model.language_model.norm.weight",
        "model.vision_model.patch_embedding.weight",
        "model.vision_model.position_embedding.weight",
        "model.vision_model.patch_layernorm.weight",
        "model.vision_model.layers.0.input_layernorm.weight",
        "model.vision_model.layers.0.post_attention_layernorm.weight",
        "model.vision_model.layers.0.self_attn.q.weight",
        "model.vision_model.layers.0.self_attn.k.weight",
        "model.vision_model.layers.0.self_attn.v.weight",
        "model.vision_model.layers.0.self_attn.out.weight",
        "model.vision_model.layers.0.layer_scale_1.gamma",
        "model.vision_model.layers.0.layer_scale_2.gamma",
        "model.vision_model.layers.0.mlp.up.weight",
        "model.vision_model.layers.0.mlp.down.weight",
        "model.vision_model.downsample.0.weight",
        "model.vision_model.downsample.1.weight",
        "model.modality_projector.weight",
        "lm_head.weight",
    ):
        assert expected in state, expected
    assert not any(
        marker in key
        for key in state
        for marker in (
            "embed_tokens",
            ".q_proj.",
            ".o_proj.",
            ".g_proj.",
            "gate_proj",
            "multi_modal_projector",
            "pre_layernorm",
            "layernorm_before",
            "lambda_1",
            "fc1",
            "downsampler",
        )
    )
    assert model.model.language_model.layers[1].mlp.router_bias.dtype == torch.float32


def test_fixture_weight_values_are_loaded_exactly(tmp_path):
    model = tiny_model(tmp_path)
    weights = load_file(str(FIXTURES / "weights.safetensors"))
    torch.testing.assert_close(
        model.model.language_model.token_embedding.weight,
        weights["model.language_model.embed_tokens.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        model.model.modality_projector.weight,
        weights["model.multi_modal_projector.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        model.model.vision_model.position_embedding.weight,
        weights["model.vision_model.embeddings.position_embedding.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        model.model.vision_model.layers[0].layer_scale_1.gamma,
        weights["model.vision_model.layers.0.lambda_1"],
        rtol=0,
        atol=0,
    )
    gate_up = weights["model.language_model.layers.1.mlp.experts.gate_up_proj"]
    experts = model.model.language_model.layers[1].mlp.experts
    torch.testing.assert_close(experts.gate[0], gate_up[0, :16, :], rtol=0, atol=0)
    torch.testing.assert_close(experts.up[0], gate_up[0, 16:, :], rtol=0, atol=0)
    torch.testing.assert_close(
        experts.down[0],
        weights["model.language_model.layers.1.mlp.experts.down_proj"][0],
        rtol=0,
        atol=0,
    )


def test_released_packed_vision_qkv_loads_in_checkpoint_order(tmp_path):
    source = _checkpoint_dir(tmp_path)
    path = source / "model.safetensors"
    state = load_file(str(path))
    slot = "model.vision_model.layers.0.self_attn"
    released_slot = "vision_model.transformer.resblocks.0.attn"
    expected = {}
    for suffix in ("weight", "bias"):
        projections = [state.pop(f"{slot}.{projection}_proj.{suffix}") for projection in ("q", "k", "v")]
        state[f"{released_slot}.in_proj_{suffix}"] = torch.cat(projections)
        expected.update({
            f"{slot}.{projection}.{suffix}": value
            for projection, value in zip(("q", "k", "v"), projections, strict=True)
        })
    save_file(state, path, metadata={"format": "pt"})
    model, info = Step3p7QModel.loader.load(
        source, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    state = model.state_dict()
    for key, value in expected.items():
        torch.testing.assert_close(state[key], value, atol=0, rtol=0)
    with torch.inference_mode():
        logits = model(CASES["image_ids"], pixel_values=CASES["pixels"], use_cache=False).logits
    _assert_finite_close(logits, CASES["mm"])

    duplicate = load_file(str(path))
    duplicate[f"{slot}.v.weight"] = torch.zeros_like(expected[f"{slot}.v.weight"])
    save_file(duplicate, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"Conflicting checkpoint keys.*self_attn\.v\.weight"):
        Step3p7QModel.loader.load(source, dtype=torch.float32)


def test_dense_logits_and_structured_output(tmp_path):
    model = tiny_model(tmp_path)
    ids = CASES["ids"]
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=False)
        embeds = model.model.language_model.token_embedding(ids)
        out_embeds = model(inputs_embeds=embeds, use_cache=False)
        kept = model(input_ids=ids, use_cache=False, logits_to_keep=2)
        labels = ids.clone()
        labels[:, 2] = -100
        labelled = model(input_ids=ids, use_cache=False, labels=labels)
    assert out.logits.shape == (1, 6, 64)
    _assert_finite_close(out.logits, CASES["dense"])
    _assert_finite_close(out_embeds.logits, CASES["dense"])
    assert kept.logits.shape == (1, 2, 64)
    torch.testing.assert_close(kept.logits, out.logits[:, -2:])
    assert labelled.loss is not None and torch.isfinite(labelled.loss)
    expected_loss = torch.nn.functional.cross_entropy(
        labelled.logits[:, :-1].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    torch.testing.assert_close(labelled.loss, expected_loss)
    with pytest.raises(ValueError, match="exactly one"):
        model()
    with pytest.raises(ValueError, match="exactly one"):
        model(input_ids=ids, inputs_embeds=embeds)


def test_prefix_and_decode_cache_transitions(tmp_path):
    model = tiny_model(tmp_path)
    ids = CASES["ids"]
    with torch.inference_mode():
        prefix = model(input_ids=ids[:, :5], use_cache=True)
        _assert_finite_close(prefix.logits, CASES["prefix"])
        cache = prefix.cache
        assert len(cache.layers) == 2
        torch.testing.assert_close(cache.layers[0].keys, CASES["0.0.keys"], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(cache.layers[0].values, CASES["0.0.values"], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(cache.layers[1].keys, CASES["0.1.keys"], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(cache.layers[1].values, CASES["0.1.values"], atol=ATOL, rtol=RTOL)
        decode = model(input_ids=ids[:, 5:6], cache=cache, use_cache=True)
        _assert_finite_close(decode.logits, CASES["decode"])
        torch.testing.assert_close(cache.layers[0].keys, CASES["1.0.keys"], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(cache.layers[0].values, CASES["1.0.values"], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(cache.layers[1].keys, CASES["1.1.keys"], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(decode.cache.layers[1].values, CASES["1.1.values"], atol=ATOL, rtol=RTOL)


def test_greedy_generation_matches_cached_and_uncached_fixture(tmp_path):
    model = tiny_model(tmp_path)
    ids = CASES["ids"]
    with torch.inference_mode():
        cached = model.generate(ids, max_new_tokens=3, do_sample=False, use_cache=True, eos_token_id=None)
        uncached = model.generate(ids, max_new_tokens=3, do_sample=False, use_cache=False, eos_token_id=None)
    assert torch.equal(cached, CASES["True"])
    assert torch.equal(uncached, CASES["False"])


def test_multimodal_global_local_and_mismatch_cases(tmp_path):
    model = tiny_model(tmp_path)
    with torch.inference_mode():
        mm = model(
            input_ids=CASES["image_ids"],
            pixel_values=CASES["pixels"],
            use_cache=False,
        )
        _assert_finite_close(mm.logits, CASES["mm"])
        mm_global_only = model(
            input_ids=CASES["image_ids"],
            pixel_values=CASES["pixels"],
            pixel_values_local=CASES["local"][:0],
            num_local_patches=[0],
            use_cache=False,
        )
        _assert_finite_close(mm_global_only.logits, CASES["mm"])
        mixed = model(
            input_ids=CASES["mixed_ids"],
            pixel_values=CASES["pixels"],
            pixel_values_local=CASES["local"],
            num_local_patches=[1],
            use_cache=False,
        )
        _assert_finite_close(mixed.logits, CASES["mixed"])
        alias = model(
            input_ids=CASES["mixed_ids"],
            pixel_values=CASES["pixels"],
            patch_pixel_values=CASES["local"],
            num_local_patches=[1],
            use_cache=False,
        )
        _assert_finite_close(alias.logits, CASES["mixed"])
    with pytest.raises(ValueError, match="image token|feature"):
        model(input_ids=CASES["image_ids"], pixel_values=CASES["pixels"], pixel_values_local=CASES["local"], use_cache=False)
    with pytest.raises(ValueError, match="image token|feature"):
        model(input_ids=CASES["mixed_ids"], pixel_values=CASES["pixels"], use_cache=False)


def test_left_padding_explicit_positions_and_chunked_cache(tmp_path):
    model = tiny_model(tmp_path)
    ids = CASES["ids"]
    padded = torch.cat([torch.zeros((1, 2), dtype=ids.dtype), ids], dim=1)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]])
    positions = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5]])
    with torch.inference_mode():
        full = model(input_ids=ids, use_cache=False).logits
        padded_out = model(
            input_ids=padded,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
        ).logits
        torch.testing.assert_close(padded_out[:, 2:], full, atol=ATOL, rtol=RTOL)
        first = model(input_ids=ids[:, :3], use_cache=True)
        second = model(input_ids=ids[:, 3:], cache=first.cache, use_cache=True)
        chunked = torch.cat((first.logits, second.logits), dim=1)
        torch.testing.assert_close(chunked, full, atol=ATOL, rtol=RTOL)


def test_vision_and_projector_shapes(tmp_path):
    model = tiny_model(tmp_path)
    with torch.inference_mode():
        vision = model.model.vision_model(CASES["pixels"])
        projected = model.model.modality_projector(vision)
    assert vision.shape == (1, 4, 128)
    assert projected.shape == (1, 4, 32)
    assert torch.isfinite(vision).all() and torch.isfinite(projected).all()


def test_released_meta_inventory_and_mtp_out_of_model(tmp_path):
    config = Step3p7Config.from_dict(RELEASED_CONFIG)
    with torch.device("meta"):
        model = Step3p7QModel.loader.build(config, dtype=torch.bfloat16)
    assert len(model.model.language_model.layers) == 45
    state = set(model.state_dict())
    assert not any(name.startswith("model.layers.45.") for name in state)
    assert not any(name.startswith("model.language_model.layers.45.") for name in state)
    assert Step3p7QModel.out_of_model_tensors.fget(
        type("Wrapper", (), {"model": type("M", (), {"config": config})()})()
    ) == {"prefixes": ["model.layers.45", "model.layers.46", "model.layers.47"]}
    for key in RELEASE:
        if key.startswith("model.layers.45.") or key.startswith("model.layers.46.") or key.startswith("model.layers.47."):
            assert Step3p7QModel.checkpoint_key_for_load(key) == key


def test_defuser_and_awq_plain_policy(tmp_path):
    model = tiny_model(tmp_path)
    assert _convert_model_with_defuser(Step3p7QModel, model, cleanup_original=False)
    wrapper = Step3p7QModel(model=model, quantized=False, quantize_config=None)
    for layer in model.model.language_model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []
    plan = wrapper.module_plan()
    assert plan.find("mlp.router").quantize is False
    assert plan.find("mlp.router_bias").quantize is False
    assert plan.find("self_attn.gate").quantize is False
    assert plan.find("mlp.experts.0.gate").quantize is True
    assert plan.find("mlp.experts.0.up").quantize is True
    assert plan.find("mlp.experts.0.down").quantize is True
    assert plan.find("mlp.shared_experts.gate").quantize is True


def _quantization_fixture(tmp_path: Path):
    source = _checkpoint_dir(tmp_path, tokenizer=True)
    samples = [
        {"input_ids": torch.tensor([[3, 8, 4, 5, 9, 7, 10, 11, 12]])},
        {"input_ids": torch.tensor([[12, 11, 10, 9, 8, 7, 6, 5, 4]])},
    ]
    return source, samples


def _quantized_modules(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }


def _expected_quantized_owners():
    owners = {
        *(f"model.language_model.layers.0.self_attn.{name}" for name in ("q", "k", "v", "out")),
        *(f"model.language_model.layers.0.mlp.{name}" for name in ("gate", "up", "down")),
        *(f"model.language_model.layers.1.self_attn.{name}" for name in ("q", "k", "v", "out")),
        *(f"model.language_model.layers.1.mlp.shared_experts.{name}" for name in ("gate", "up", "down")),
    }
    for expert in range(4):
        owners.update(
            f"model.language_model.layers.1.mlp.experts.{expert}.{name}"
            for name in ("gate", "up", "down")
        )
    return owners


def test_gptq_tiny_quantize_save_reload_generate(tmp_path):
    source, samples = _quantization_fixture(tmp_path)
    qcfg = GPTQConfig(bits=4, group_size=-1, device="cpu", offload_to_disk=False)
    wrapper = GPTQModel.load(
        str(source),
        quant=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.bfloat16,
    )
    expected = _expected_quantized_owners()
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    actual = _quantized_modules(wrapper.model)
    assert set(actual) == expected
    assert {type(module) for module in actual.values()} == {TorchLinear}
    assert not isinstance(wrapper.model.model.vision_model.layers[0].self_attn.q, BaseQuantLinear)
    assert not isinstance(wrapper.model.model.modality_projector, BaseQuantLinear)
    ids = CASES["ids"]
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
        cached = wrapper.model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=True, eos_token_id=None)
        uncached = wrapper.model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=False, eos_token_id=None)
    assert torch.isfinite(logits).all()
    assert torch.equal(cached, uncached)
    saved = tmp_path / "saved_gptq"
    wrapper.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, device="cpu", dtype=torch.bfloat16)
    assert (saved / "processor_config.json").is_file()
    assert reloaded.processor.image_token_len == 4
    image_inputs = reloaded.processor(
        text="<im_patch> w3",
        images=Image.new("RGB", (64, 64), color="red"),
        return_tensors="pt",
    )
    assert set(_quantized_modules(reloaded.model)) == expected
    with torch.inference_mode():
        assert torch.isfinite(reloaded.model(**image_inputs, use_cache=False).logits).all()
        torch.testing.assert_close(
            reloaded.model(ids, use_cache=False).logits,
            logits,
            rtol=1e-3,
            atol=1e-3,
        )
        assert torch.equal(
            reloaded.model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=True, eos_token_id=None),
            cached,
        )


def test_awq_plain_tiny_quantize_save_reload(tmp_path):
    source, samples = _quantization_fixture(tmp_path)
    qcfg = AWQConfig(bits=4, group_size=16, device="cpu", fallback=None, offload_to_disk=False)
    wrapper = GPTQModel.load(
        str(source),
        quant=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.bfloat16,
    )
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    expected = _expected_quantized_owners()
    actual = _quantized_modules(wrapper.model)
    assert set(actual) == expected
    assert {type(module) for module in actual.values()} == {AwqTorchLinear}
    saved = tmp_path / "saved_awq"
    wrapper.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, device="cpu", dtype=torch.bfloat16)
    assert set(_quantized_modules(reloaded.model)) == expected


def test_tokenizer_backend_selection_and_hostile_auto_map_ignored(tmp_path):
    source = _checkpoint_dir(tmp_path, tokenizer=True)
    payload = json.loads((source / "config.json").read_text())
    payload["auto_map"] = {
        "AutoConfig": "evil_config.EvilConfig",
        "AutoModelForCausalLM": "evil_model.EvilModel",
        "AutoTokenizer": "evil_tokenizer.EvilTokenizer",
    }
    (source / "config.json").write_text(json.dumps(payload))
    for name in ("evil_config", "evil_model", "evil_tokenizer"):
        (source / f"{name}.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    loaded = GPTQModel.load(
        str(source),
        device="cpu",
        dtype=torch.float32,
        remote=RemoteCodeConfig(model=True, tokenizer=True),
        backend=BACKEND.TORCH,
    )
    assert isinstance(loaded.model, Step3p7ForConditionalGeneration)
    tokenizer = Step3p7QModel.loader.load_tokenizer(str(source))
    assert type(tokenizer).__name__ == "TokenizersBackend"

    config = Step3p7Config.load(source)
    for name_or_path in (
        "stepfun-ai/Step-3.7-Flash",
        "StepFun-AI/Step-3.7-Flash",
        "stepfun-ai/step-3.7-flash-preview",
    ):
        config._name_or_path = name_or_path
        assert NativeTokenizer.tokenizer_class(source, config=config) is TokenizersBackend
    assert type(load_model_config(str(source), trust_remote_code=True)) is Step3p7Config


def test_public_load_processes_image_chat_without_processor_sidecar(tmp_path):
    source = _checkpoint_dir(tmp_path, tokenizer=True)
    (source / "chat_template.jinja").write_text(
        "{% for item in messages[0]['content'] %}"
        "{% if item['type'] == 'image' %}<im_patch>"
        "{% else %}{{ item['text'] }}{% endif %}{% endfor %}"
    )
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), color="red").save(image)
    wrapper = GPTQModel.load(str(source), device="cpu", dtype=torch.float32, backend=BACKEND.TORCH)
    batch = wrapper.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "path": str(image)}, {"type": "text", "text": "w3"}]}],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"image_size": 56},
    )
    assert batch["input_ids"].tolist() == [[3, 63, 63, 63, 63, 4, 8]]
    assert batch["pixel_values"].shape == (1, 3, 56, 56)
    with torch.inference_mode():
        assert torch.isfinite(wrapper.model(**batch, use_cache=False).logits).all()


def test_awq_declares_no_folds_and_keeps_plain_quantization_path(tmp_path):
    model = tiny_model(tmp_path)
    assert _convert_model_with_defuser(Step3p7QModel, model, cleanup_original=False)
    wrapper = Step3p7QModel(
        model=model,
        quantized=False,
        quantize_config=AWQConfig(device="cpu", group_size=16, offload_to_disk=False),
    )
    for layer in model.model.language_model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []
    plan = wrapper.module_plan()
    assert plan.find("mlp.experts.0.gate").quantize
    assert not plan.find("mlp.router").quantize
    assert not plan.find("mlp.router_bias").quantize
    assert not plan.find("self_attn.q_norm").quantize


def test_canonical_save_reload_and_mtp_strict_boundaries(tmp_path):
    model = tiny_model(tmp_path / "load")
    ids = CASES["ids"]
    saved = tmp_path / "saved"
    model.save(saved)
    saved_state = load_file(str(saved / "model.safetensors"))
    for key in (
        "model.language_model.token_embedding.weight",
        "model.language_model.layers.0.self_attn.q.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.1.mlp.router.weight",
        "model.language_model.layers.1.mlp.router_bias",
        "model.language_model.layers.1.mlp.experts.gate",
        "model.language_model.layers.1.mlp.experts.up",
        "model.language_model.layers.1.mlp.experts.down",
        "model.vision_model.patch_embedding.weight",
        "model.vision_model.layers.0.self_attn.q.weight",
        "model.modality_projector.weight",
        "lm_head.weight",
    ):
        assert key in saved_state, key
    assert not any(
        key.endswith("$") or ".q_proj.norm." in key for key in saved_state
    )
    assert not any(
        marker in key
        for key in saved_state
        for marker in ("embed_tokens", "q_proj", "multi_modal_projector")
    )

    reloaded, info = Step3p7QModel.loader.load(
        saved,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded(ids, use_cache=False).logits,
            model(ids, use_cache=False).logits,
            rtol=0,
            atol=0,
        )

    mtp_source = _checkpoint_dir(tmp_path / "mtp")
    payload = json.loads((mtp_source / "config.json").read_text())
    text = payload["text_config"]
    text["num_hidden_layers"] = 45
    text["num_nextn_predict_layers"] = 3
    text["layer_types"] = [
        "full_attention" if index % 4 == 0 else "sliding_attention"
        for index in range(48)
    ]
    text["rope_theta"] = [
        5_000_000.0 if index % 4 == 0 else 10_000.0 for index in range(48)
    ]
    text["partial_rotary_factors"] = [
        0.5 if index % 4 == 0 else 1.0 for index in range(48)
    ]
    text["swiglu_limits"] = [0.0] * 48
    text["swiglu_limits_shared"] = [0.0] * 48
    text["mlp_layer_types"] = ["dense"] * 45
    (mtp_source / "config.json").write_text(json.dumps(payload))
    mtp_config = Step3p7Config.from_dict(payload)
    mtp_model = Step3p7QModel.loader.build(
        mtp_config, dtype=torch.float32
    )
    mtp_model.save(mtp_source)
    state = load_file(str(mtp_source / "model.safetensors"))
    mtp_key = "model.layers.45.input_layernorm.weight"
    state[mtp_key] = torch.ones(32)
    save_file(state, mtp_source / "model.safetensors", metadata={"format": "pt"})
    loaded, info = Step3p7QModel.loader.load(
        mtp_source,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert mtp_key in info["unexpected_keys"]
    assert not info["missing_keys"]
    wrapper = Step3p7QModel(model=loaded, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.45", "model.layers.46", "model.layers.47"]
    }

    missing_source = _checkpoint_dir(tmp_path / "missing")
    state = load_file(str(missing_source / "model.safetensors"))
    state.pop("model.language_model.layers.0.self_attn.q_proj.weight")
    save_file(state, missing_source / "model.safetensors", metadata={"format": "pt"})
    loaded, info = Step3p7QModel.loader.load(
        missing_source,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert "model.language_model.layers.0.self_attn.q.weight" in info["missing_keys"]
    missing_weight = loaded.model.language_model.layers[0].self_attn.q.weight
    assert missing_weight.shape == (32, 32)
    assert torch.isfinite(missing_weight).all()
    assert missing_weight.abs().sum() > 0

    duplicate_source = _checkpoint_dir(tmp_path / "duplicate")
    state = load_file(str(duplicate_source / "model.safetensors"))
    state["model.language_model.layers.0.self_attn.q.weight"] = torch.zeros(
        32, 32
    )
    save_file(
        state, duplicate_source / "model.safetensors", metadata={"format": "pt"}
    )
    with pytest.raises(ValueError, match="Conflicting checkpoint keys"):
        Step3p7QModel.loader.load(
            duplicate_source, dtype=torch.float32, output_loading_info=True
        )


def test_multimodal_generation_and_unequal_local_counts(tmp_path):
    model = tiny_model(tmp_path)
    with torch.inference_mode():
        cached = model.generate(
            CASES["image_ids"],
            pixel_values=CASES["pixels"],
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
        )
        uncached = model.generate(
            CASES["image_ids"],
            pixel_values=CASES["pixels"],
            max_new_tokens=2,
            do_sample=False,
            use_cache=False,
            eos_token_id=None,
        )
        assert torch.equal(cached, uncached)

        global_pixels = CASES["pixels"].repeat(2, 1, 1, 1)
        local_pixels = CASES["local"]
        ids = torch.cat(
            (
                torch.tensor([[3]]),
                torch.full((1, 9), 63, dtype=torch.long),
                torch.tensor([[4]]),
            ),
            dim=1,
        )
        out = model(
            input_ids=ids,
            pixel_values=global_pixels,
            pixel_values_local=local_pixels,
            num_local_patches=[1, 0],
            use_cache=False,
        )
        assert out.logits.shape == (1, 11, 64)
        assert torch.isfinite(out.logits).all()
        global_only = model(
            input_ids=CASES["image_ids"],
            pixel_values=CASES["pixels"],
            use_cache=False,
        )
        assert torch.isfinite(global_only.logits).all()
    with torch.inference_mode(), pytest.raises(ValueError, match="num_local_patches"):
        model(
            input_ids=ids,
            pixel_values=global_pixels,
            pixel_values_local=local_pixels,
            num_local_patches=[0, 0],
            use_cache=False,
        )


def test_batch_cannot_split_image_features_across_prompts(tmp_path):
    model = tiny_model(tmp_path)
    pixels = torch.cat((CASES["pixels"], -CASES["pixels"]))
    # Both batches have eight slots, but each global image owns four.
    ids = torch.tensor([[3, 63, 63, 63, 63, 4], [3, 63, 63, 63, 63, 4]])
    with torch.inference_mode():
        logits = model(ids, pixel_values=pixels, use_cache=False).logits
        for row in range(2):
            single = model(ids[row:row + 1], pixel_values=pixels[row:row + 1], use_cache=False)
            _assert_finite_close(logits[row], single.logits[0])
        ids[0, 4], ids[1, 5] = 4, 63
        with pytest.raises(ValueError, match="complete image token groups"):
            model(ids, pixel_values=pixels, use_cache=False)


@pytest.mark.parametrize("use_cache", [False, True])
def test_beams_keep_complete_image_groups_in_prompt_order(tmp_path, use_cache):
    model = tiny_model(tmp_path)
    ids = torch.tensor([[3, *([63] * 9), 4], [*([0] * 4), 3, *([63] * 5), 4]])
    mask = ids.ne(0)
    pixels = torch.cat((CASES["pixels"], -CASES["pixels"], CASES["pixels"] * 0.5))
    crops = torch.cat((CASES["local"], -CASES["local"]))
    media = {
        "pixel_values": pixels,
        "pixel_values_local": crops,
        "num_local_patches": torch.tensor([1, 0, 1]) if use_cache else [1, 0, 1],
    }
    with torch.inference_mode():
        positions = (mask.long().cumsum(dim=-1) - 1).masked_fill(~mask, 0)
        baseline = model(ids, attention_mask=mask, position_ids=positions, use_cache=False, **media).logits[:, -1]
        result = model.generate(
            ids,
            attention_mask=mask,
            num_beams=2,
            do_sample=False,
            max_new_tokens=2,
            use_cache=use_cache,
            eos_token_id=None,
            suppress_tokens=[63],
            return_dict_in_generate=True,
            output_logits=True,
            **media,
        )
    _assert_finite_close(result.logits[0], baseline.repeat_interleave(2, dim=0))


def test_generation_honors_static_cache_selection(tmp_path):
    model = tiny_model(tmp_path)
    ids = CASES["ids"]
    with torch.inference_mode():
        outputs = [
            model.generate(
                ids,
                max_new_tokens=2,
                do_sample=False,
                eos_token_id=None,
                disable_compile=True,
                cache_implementation=implementation,
                return_dict_in_generate=True,
                output_logits=True,
            )
            for implementation in ("dynamic", "static")
        ]
    dynamic, static = outputs
    assert isinstance(static.cache, StaticCache)
    assert torch.equal(static.sequences, dynamic.sequences)
    for actual, expected in zip(static.logits, dynamic.logits):
        _assert_finite_close(actual, expected)


def test_router_ties_bias_expert_banks_and_swiglu_limits(tmp_path):
    from gptqmodel.models.ports.step3p7.modeling_step3p7 import (
        Step3p7Experts,
        Step3p7MLP,
        Step3p7MoE,
    )

    model = tiny_model(tmp_path)
    moe_layer = model.model.language_model.layers[1].mlp
    router = moe_layer.router
    hidden = torch.zeros((2, 32))
    with torch.no_grad():
        router.weight.zero_()
        moe_layer.router_bias.zero_()
    _, weights, selected = router(hidden, moe_layer.router_bias)
    assert selected.tolist() == [[0, 1], [0, 1]]
    torch.testing.assert_close(
        weights, torch.full((2, 2), 1.5), atol=1e-6, rtol=1e-6
    )

    with torch.no_grad():
        router.weight[:, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
        moe_layer.router_bias.copy_(torch.tensor([0.0, 2.0, 0.0, 0.0]))
        hidden = torch.zeros((1, 32))
        hidden[0, 0] = 1.0
    _, weights, selected = router(hidden, moe_layer.router_bias)
    probabilities = torch.sigmoid(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    assert selected.tolist() == [[1, 3]]
    expected_weights = probabilities[[1, 3]]
    expected_weights = expected_weights / expected_weights.sum() * 3.0
    torch.testing.assert_close(
        weights, expected_weights.unsqueeze(0), atol=1e-6, rtol=1e-6
    )

    experts = moe_layer.experts
    tokens = torch.tensor(
        [[0.5, -0.25, *([0.0] * 30)], [-1.0, 0.75, *([0.0] * 30)]]
    )
    selected = torch.tensor([[0, 1], [3, 2]])
    routing_weights = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
    actual = experts(tokens, selected, routing_weights)
    manual = torch.zeros_like(tokens)
    for token_index in range(2):
        for slot in range(2):
            expert_index = int(selected[token_index, slot])
            token = tokens[token_index : token_index + 1].float()
            gate = torch.nn.functional.silu(
                torch.nn.functional.linear(
                    token, experts.gate[expert_index].float()
                )
            )
            up = torch.nn.functional.linear(
                token, experts.up[expert_index].float()
            )
            expert_output = torch.nn.functional.linear(
                gate * up, experts.down[expert_index].float()
            )
            manual[token_index] += (
                expert_output[0]
                * routing_weights[token_index, slot].float()
            )
    torch.testing.assert_close(actual, manual, atol=1e-5, rtol=1e-5)

    config = model.config.text_config
    mlp = Step3p7MLP(config, intermediate_size=4, limit=1.0)
    experts_limited = Step3p7Experts(config, limit=1.0)
    with torch.no_grad():
        mlp.gate.weight.zero_()
        mlp.up.weight.zero_()
        mlp.down.weight.zero_()
        mlp.gate.weight[0, 0] = 1.0
        mlp.up.weight[0, 0] = 1.0
        mlp.down.weight[:, 0] = 1.0
        experts_limited.gate.zero_()
        experts_limited.up.zero_()
        experts_limited.down.zero_()
        experts_limited.gate[0, 0, 0] = 1.0
        experts_limited.up[0, 0, 0] = 1.0
        experts_limited.down[0, :, 0] = 1.0
    hidden = torch.zeros((1, 32))
    hidden[0, 0] = 10.0
    expected_mlp = torch.zeros_like(hidden)
    expected_mlp[0, :] = torch.nn.functional.silu(
        torch.tensor(10.0)
    ).clamp(max=1.0) * torch.tensor(10.0).clamp(min=-1.0, max=1.0)
    torch.testing.assert_close(
        mlp(hidden), expected_mlp, atol=1e-6, rtol=1e-6
    )
    routed = experts_limited(
        hidden,
        torch.tensor([[0]]),
        torch.tensor([[1.0]]),
    )
    torch.testing.assert_close(routed, expected_mlp, atol=1e-6, rtol=1e-6)
    assert Step3p7MLP(config, intermediate_size=4, limit=0).limit is None
    assert Step3p7Experts(config, limit=0).limit is None
    moe = Step3p7MoE(config, routed_limit=7, shared_limit=16)
    assert moe.experts.limit == 7.0
    assert moe.shared_experts.limit == 16.0


def test_step3p7_loads_without_transformers(tmp_path):
    source = _checkpoint_dir(tmp_path)
    script = """
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

import torch
from gptqmodel.models.definitions.step3p7 import Step3p7QModel
from gptqmodel.models.ports.step3p7.configuration_step3p7 import Step3p7Config

source = sys.argv[1]
config = Step3p7Config.from_pretrained(source)
assert config.model_type == "step3p7"
model, info = Step3p7QModel.loader.load(
    source,
    dtype=torch.float32,
    attn_implementation="eager",
    output_loading_info=True,
)
assert not info["missing_keys"] and not info["unexpected_keys"]
ids = torch.tensor([[3, 8, 4, 5, 9, 7]])
with torch.inference_mode():
    logits = model(input_ids=ids, use_cache=False).logits
assert logits.shape == (1, 6, 64) and torch.isfinite(logits).all()
assert not any(
    name == "transformers" or name.startswith("transformers.")
    for name in sys.modules
)
print("STEP3P7_WITHOUT_TRANSFORMERS_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    completed = subprocess.run(
        [sys.executable, "-c", script, str(source)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0 and "STEP3P7_WITHOUT_TRANSFORMERS_OK" in completed.stdout, (
        f"exit={completed.returncode}\nstdout:\n{completed.stdout[-2000:]}\n"
        f"stderr:\n{completed.stderr[-2000:]}"
    )


@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_step3p7_attention_uses_query_pre_attn_scalar(layer_idx, dtype):
    from gptqmodel.models.ports.step3p7.modeling_step3p7 import (
        Step3p7Attention,
        apply_partial_rotary_pos_emb,
    )
    from gptqmodel_torch.attention import expand_grouped_kv

    payload = json.loads(json.dumps(CONFIG))
    payload["text_config"]["query_pre_attn_scalar"] = 16
    text_cfg = Step3p7Config.from_dict(payload).text_config
    text_cfg._attn_implementation = "eager"

    torch.manual_seed(0)
    attn = Step3p7Attention(text_cfg, layer_idx).to(dtype).eval()
    assert attn.head_dim == 8
    assert attn.scaling == 16**-0.5

    hidden = torch.randn(2, 7, text_cfg.hidden_size, dtype=dtype)
    rotary_dim = 4
    cos = torch.ones(2, 7, rotary_dim, dtype=dtype)
    sin = torch.zeros(2, 7, rotary_dim, dtype=dtype)
    causal = torch.full((1, 1, 7, 7), torch.finfo(dtype).min, dtype=dtype).triu(1)
    out, weights = attn(hidden, position_embeddings=(cos, sin), attention_mask=causal)

    query = attn.q(hidden).view(2, 7, attn.heads, attn.head_dim).transpose(1, 2)
    key = attn.k(hidden).view(2, 7, attn.kv_heads, attn.head_dim).transpose(1, 2)
    value = attn.v(hidden).view(2, 7, attn.kv_heads, attn.head_dim).transpose(1, 2)
    if attn.q_norm is not None:
        query = attn.q_norm(query)
        key = attn.k_norm(key)
    if attn.use_rope:
        query, key = apply_partial_rotary_pos_emb(query, key, cos, sin)
    key_exp = expand_grouped_kv(key, attn.num_key_value_groups)
    val_exp = expand_grouped_kv(value, attn.num_key_value_groups)
    ref_weights = (
        torch.matmul(query, key_exp.transpose(-2, -1)) * (16**-0.5) + causal
    ).softmax(-1, dtype=torch.float32).to(dtype)
    head_dim_weights = (
        torch.matmul(query, key_exp.transpose(-2, -1)) * (attn.head_dim**-0.5) + causal
    ).softmax(-1, dtype=torch.float32).to(dtype)
    ref_ctx = torch.matmul(ref_weights, val_exp).transpose(1, 2)
    if attn.gate is not None:
        ref_ctx = ref_ctx * attn.gate(hidden).sigmoid().unsqueeze(-1)
    ref_out = attn.out(ref_ctx.reshape(2, 7, -1))

    assert torch.equal(weights, ref_weights)
    assert torch.equal(out, ref_out)
    assert not torch.equal(weights, head_dim_weights)

    for unset in ("omit", None):
        fallback_payload = json.loads(json.dumps(CONFIG))
        if unset == "omit":
            fallback_payload["text_config"].pop("query_pre_attn_scalar", None)
        else:
            fallback_payload["text_config"]["query_pre_attn_scalar"] = None
        fallback_cfg = Step3p7Config.from_dict(fallback_payload).text_config
        fallback_attn = Step3p7Attention(fallback_cfg, layer_idx)
        assert fallback_attn.scaling == fallback_attn.head_dim**-0.5
