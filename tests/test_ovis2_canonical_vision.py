# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ovis2 vision blocks use canonical containers and round-trip released keys."""

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.attention_keys import resolve_projection_name
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.ovis_legacy import StandaloneLegacyOvis


_QUANT = {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"}
_NATIVE_VISION = "model.vision_tower.transformer.encoder.layers.0."


def _native_model():
    from gptqmodel.models.ports.native.ovis2.configuration_ovis2 import Ovis2Config
    from gptqmodel.models.ports.native.ovis2.modeling_ovis2 import Ovis2ForConditionalGeneration

    torch.manual_seed(7)
    config = Ovis2Config(
        hidden_size=32, vocab_size=80, tie_word_embeddings=False, image_token_id=70,
        visual_indicator_token_ids=(71, 72, 73, 74, 75),
        text_config={"model_type": "qwen2", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 80,
                     "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "image_size": 6, "patch_size": 2,
                       "num_hidden_layers": 2, "num_attention_heads": 2, "vocab_size": 32, "hidden_stride": 2},
    )
    config._attn_implementation = "eager"
    return Ovis2ForConditionalGeneration(config).eval()


def _vision_config():
    return {"image_size": 6, "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
            "layers_hidden": 2, "patch_size": 2, "rms_norm_eps": 1e-5, "hidden_act": "silu",
            "qkv_bias": False}


def _text_config():
    return {"model_type": "qwen2", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 80,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "tie_word_embeddings": False}


def _community_config():
    return {"model_type": "ovis2", "text_config": _text_config(), "vision_config": _vision_config(),
            "hidden_stride": 2, "vocab_size": 32, "quantization_config": _QUANT}


def _publisher_config():
    return {"model_type": "ovis", "llm_config": _text_config(),
            "visual_tokenizer_config": {"hidden_stride": 2, "vocab_size": 32,
                                        "model_type": "aimv2_visual_tokenizer",
                                        "backbone_config": _vision_config() | {"model_type": "aimv2"}},
            "quantization_config": _QUANT}


def _community_released(state):
    released = {}
    for name, value in state.items():
        if name.startswith("model.vision_tower.transformer."):
            name = (
                name.replace(".self_attn.q.", ".attention.q_proj.")
                .replace(".self_attn.k.", ".attention.k_proj.")
                .replace(".self_attn.v.", ".attention.v_proj.")
                .replace(".self_attn.out.", ".attention.out_proj.")
                .replace(".mlp.gate.", ".ffn.gate_proj.")
                .replace(".mlp.up.", ".ffn.up_proj.")
                .replace(".mlp.down.", ".ffn.down_proj.")
                .replace(".input_layernorm.", ".rms_norm1.")
                .replace(".post_attention_layernorm.", ".rms_norm2.")
            )
        released[name] = value
    return released


def _publisher_released(state):
    from tests.test_standalone_ovis_legacy import _tensor_layout

    return _tensor_layout(state, to_publisher=True)


def _write_source(path, config, state):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    SafeTensors.save(path / "model.safetensors", {name: value.contiguous() for name, value in state.items()})


def test_ovis2_vision_blocks_register_canonical_containers():
    for config in (_community_config(), _publisher_config()):
        with torch.device("meta"):
            model = StandaloneLegacyOvis(config)
        if model.community:
            block = model.model.vision_tower.transformer.encoder.layers[0]
            assert [resolve_projection_name(block.self_attn, role) for role in ("q", "k", "v", "out")] == [
                "q", "k", "v", "out",
            ]
        else:
            block = model.visual_tokenizer.backbone.trunk.blocks[0]
            assert resolve_projection_name(block.self_attn, "out") == "out"
            assert hasattr(block.self_attn, "fused_qkv")
        children = dict(block.named_children())
        assert {"self_attn", "mlp", "input_layernorm", "post_attention_layernorm"} <= set(children)
        assert not {"attention", "attn", "ffn", "rms_norm1", "norm_1"} & set(children)

    native = _native_model()
    layer = native.model.vision_tower.transformer.encoder.layers[0]
    assert hasattr(layer, "self_attn") and hasattr(layer, "mlp")
    assert hasattr(layer, "input_layernorm") and hasattr(layer, "post_attention_layernorm")
    assert not hasattr(layer, "ffn") and not hasattr(layer, "rms_norm1")


def test_native_ovis2_released_keys_map_to_canonical():
    from gptqmodel.models.definitions.ovis2 import Ovis2QModel

    model = _native_model()
    pairs = {
        _NATIVE_VISION + "attention.q_proj.weight": _NATIVE_VISION + "self_attn.q.weight",
        _NATIVE_VISION + "attention.k_proj.weight": _NATIVE_VISION + "self_attn.k.weight",
        _NATIVE_VISION + "attention.v_proj.weight": _NATIVE_VISION + "self_attn.v.weight",
        _NATIVE_VISION + "attention.out_proj.weight": _NATIVE_VISION + "self_attn.out.weight",
        _NATIVE_VISION + "ffn.gate_proj.weight": _NATIVE_VISION + "mlp.gate.weight",
        _NATIVE_VISION + "ffn.up_proj.weight": _NATIVE_VISION + "mlp.up.weight",
        _NATIVE_VISION + "ffn.down_proj.weight": _NATIVE_VISION + "mlp.down.weight",
        _NATIVE_VISION + "rms_norm1.weight": _NATIVE_VISION + "input_layernorm.weight",
        _NATIVE_VISION + "rms_norm2.weight": _NATIVE_VISION + "post_attention_layernorm.weight",
    }
    for released, canonical in pairs.items():
        assert Ovis2QModel.checkpoint_key_for_load(released) == canonical
        assert Ovis2QModel.checkpoint_key_for_save(canonical) == released
    assert set(pairs.values()) <= set(model.state_dict())
    assert not set(pairs) & set(model.state_dict())


def test_native_ovis2_released_checkpoint_round_trip(tmp_path):
    from gptqmodel.models.definitions.ovis2 import Ovis2QModel

    model = _native_model()
    config = model.config.to_dict()
    config["_attn_implementation"] = "eager"
    released = {Ovis2QModel.checkpoint_key_for_save(name): value for name, value in model.state_dict().items()}
    source = tmp_path / "source"
    _write_source(source, config, released)
    loaded, info = Ovis2QModel.loader.from_pretrained(
        source, output_loading_info=True, attn_implementation="eager",
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert set(loaded.state_dict()) == set(model.state_dict())


@pytest.mark.parametrize("variant", ("community", "publisher"))
def test_standalone_ovis2_released_schema_round_trip(tmp_path, variant):
    model = _native_model()
    config = model.config.to_dict()
    state = dict(model.state_dict())
    if variant == "community":
        released = _community_released(state)
        vision_prefix = "model.vision_tower.transformer.encoder.layers.0."
        expected_vision = {
            vision_prefix + "attention.q_proj.weight",
            vision_prefix + "attention.k_proj.weight",
            vision_prefix + "attention.v_proj.weight",
            vision_prefix + "attention.out_proj.weight",
            vision_prefix + "ffn.gate_proj.weight",
            vision_prefix + "ffn.up_proj.weight",
            vision_prefix + "ffn.down_proj.weight",
            vision_prefix + "rms_norm1.weight",
            vision_prefix + "rms_norm2.weight",
        }
        canonical_vision = {
            vision_prefix + "self_attn.q.weight",
            vision_prefix + "self_attn.k.weight",
            vision_prefix + "self_attn.v.weight",
            vision_prefix + "self_attn.out.weight",
            vision_prefix + "mlp.gate.weight",
            vision_prefix + "mlp.up.weight",
            vision_prefix + "mlp.down.weight",
            vision_prefix + "input_layernorm.weight",
            vision_prefix + "post_attention_layernorm.weight",
        }
    else:
        options = config.pop("vision_config") | {"model_type": "aimv2_visual_tokenizer"}
        options["backbone_config"] = options.copy() | {"model_type": "aimv2"}
        config.update(
            model_type="ovis",
            architectures=["Ovis"],
            llm_config=config.pop("text_config"),
            visual_tokenizer_config=options,
        )
        released = _publisher_released(state)
        vision_prefix = "visual_tokenizer.backbone.trunk.blocks.0."
        expected_vision = {
            vision_prefix + "attn.qkv.weight",
            vision_prefix + "attn.proj.weight",
            vision_prefix + "mlp.fc1.weight",
            vision_prefix + "mlp.fc3.weight",
            vision_prefix + "mlp.fc2.weight",
            vision_prefix + "norm_1.weight",
            vision_prefix + "norm_2.weight",
        }
        canonical_vision = {
            vision_prefix + "self_attn.fused_qkv.weight",
            vision_prefix + "self_attn.out.weight",
            vision_prefix + "mlp.gate.weight",
            vision_prefix + "mlp.up.weight",
            vision_prefix + "mlp.down.weight",
            vision_prefix + "input_layernorm.weight",
            vision_prefix + "post_attention_layernorm.weight",
        }
    source = tmp_path / "source"
    _write_source(source, config, released)
    packed = tmp_path / "packed"
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format="gptq_v2")
    saved = set(dict(checkpoint_tensors(packed)))
    assert expected_vision <= saved
    assert not canonical_vision & saved
    loaded = load_checkpoint(packed, device="cpu", dtype=torch.float32)
    assert canonical_vision <= set(loaded.state_dict())
    pixels = torch.randn(2, 3, 6, 6, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        if variant == "community":
            expected = model.model.vision_tower.transformer(pixels).last_hidden_state
            got = loaded.model.vision_tower._encode(pixels)
        else:
            transformer = model.model.vision_tower.transformer
            expected = transformer.encoder(transformer.embeddings(pixels)).last_hidden_state
            got = loaded.visual_tokenizer._encode(pixels)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
