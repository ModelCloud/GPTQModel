# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Issue #6360: SGLang must load Qwen2-VL / Qwen2.5-VL GPTQ checkpoints.

SGLang's Qwen VL ``load_weights`` only maps the source HF checkpoint layout
(``model.layers.*``, ``visual.*``, ``lm_head.*``), and its GPTQ loader uses
the ``dynamic`` ``-:`` rules to decide which modules stay dense. GPT-QModel
used to write the Transformers 5 runtime names
(``model.language_model.*``, ``model.visual.*``) and never declared the dense
vision tower, so SGLang failed twice: first on the language-model keys
(``model.language_model.layers.0.mlp.gate_up_proj.g_idx``), then on the dense
``visual.blocks.*`` weights. Fixing only one defect is not enough.
"""

import json
import os

import pcre
import pytest
import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig, QuantizeConfig
from gptqmodel.models.definitions.qwen2_5_vl import Qwen2_5_VLQModel
from gptqmodel.models.definitions.qwen2_vl import Qwen2VLQModel
from gptqmodel.models.ports.native.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from gptqmodel.models.ports.qwen2_vl import Qwen2VLConfig


# The GPTQ counterpart of the #6192 AWQ exclusion. The optional `model.`
# prefix also matches the runtime module names.
VISION_DYNAMIC_RULE = r"-:(?:model\.)?visual\..*"


def _qwen2_5_vl_config():
    return Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "window_size": 8,
            "fullatt_block_indexes": [0],
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )


def _qwen2_vl_config():
    return Qwen2VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )


FAMILIES = [
    pytest.param(Qwen2_5_VLQModel, _qwen2_5_vl_config, id="qwen2.5-vl"),
    pytest.param(Qwen2VLQModel, _qwen2_vl_config, id="qwen2-vl"),
]


def _save_tokenizer(path):
    # Synthetic vocabulary for the tiny native model, not a released tokenizer.
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    backend = Tokenizer(
        WordLevel({"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "a": 4, "b": 5, "c": 6, "d": 7}, unk_token="[UNK]")
    )
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    ).save_pretrained(str(path))


def _prepare_source(definition, config, path):
    config.text_config.tie_word_embeddings = False
    definition.loader.build(config, attn_implementation="eager").save(str(path))
    _save_tokenizer(path)


def _text_inputs():
    return {
        "input_ids": torch.tensor([[1, 4, 7, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]]),
        "attention_mask": torch.ones(1, 16, dtype=torch.long),
    }


def _quantize(definition, source, monkeypatch):
    # Pretokenized CPU calibration: this regression is about the published
    # checkpoint, not the multimodal processor.
    monkeypatch.setattr(definition, "require_load_processor", False)
    monkeypatch.setattr(
        definition,
        "prepare_dataset",
        lambda self, calibration_dataset, **kwargs: calibration_dataset,
    )
    quantize_config = QuantizeConfig(bits=4, group_size=16, desc_act=False, lm_head=False, placement=PlacementConfig(device="cpu"))
    model = GPTQModel.load(
        str(source),
        quantization=quantize_config,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    inputs = _text_inputs()
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)
    return model, inputs


def _logits(model, inputs):
    with torch.inference_mode():
        return model(**inputs).logits


def _saved_keys(directory):
    keys = []
    for filename in sorted(os.listdir(directory)):
        if filename.endswith(".safetensors"):
            with safe_open(os.path.join(directory, filename), framework="pt", device="cpu") as checkpoint:
                keys.extend(checkpoint.keys())
    return keys


def _prefixes(keys):
    return {".".join(key.split(".")[:2]) for key in keys}


def _quantization_payload(directory, filename):
    payload = json.loads((directory / filename).read_text(encoding="utf-8"))
    return payload["quantization_config"] if filename == "config.json" else payload


@pytest.mark.parametrize("definition", [Qwen2_5_VLQModel, Qwen2VLQModel])
def test_checkpoint_key_mapping_matches_transformers_source_layout(definition):
    """The mapping is the inverse of the Qwen2VL HF conversion map."""

    save = definition.checkpoint_key_for_save
    load = definition.checkpoint_key_for_load
    cases = {
        "model.language_model.layers.0.mlp.gate_proj.weight": "model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.g_idx": "model.layers.0.mlp.gate_proj.g_idx",
        "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
        "model.language_model.norm.weight": "model.norm.weight",
        "model.visual.blocks.0.mlp.gate_proj.weight": "visual.blocks.0.mlp.gate_proj.weight",
        "model.visual.merger.mlp.0.weight": "visual.merger.mlp.0.weight",
        "lm_head.weight": "lm_head.weight",
        # Headless `*_text` backbones keep their root-level names.
        "layers.0.self_attn.q_proj.weight": "layers.0.self_attn.q_proj.weight",
        "embed_tokens.weight": "embed_tokens.weight",
    }
    for runtime_key, checkpoint_key in cases.items():
        assert save(runtime_key) == checkpoint_key
        assert load(checkpoint_key) == runtime_key

    canonical = {
        "model.language_model.layers.0.self_attn.q.qweight": "model.layers.0.self_attn.q_proj.qweight",
        "model.language_model.layers.0.mlp.gate.scales": "model.layers.0.mlp.gate_proj.scales",
        "model.language_model.token_embedding.weight": "model.embed_tokens.weight",
        "model.visual.blocks.0.self_attn.fused_qkv.weight": "visual.blocks.0.attn.qkv.weight",
    }
    for runtime_key, source_key in canonical.items():
        assert save(runtime_key) == source_key

    # Source-layout keys are final; saving must not apply the rename twice.
    assert save("model.layers.0.self_attn.q_proj.weight") == "model.layers.0.self_attn.q_proj.weight"
    assert save("visual.blocks.0.mlp.gate_proj.weight") == "visual.blocks.0.mlp.gate_proj.weight"
    # Runtime-layout keys from checkpoints written before the fix load as-is.
    for runtime_key in (
        "model.language_model.layers.0.mlp.gate_proj.qweight",
        "model.visual.blocks.0.attn.qkv.weight",
    ):
        assert load(runtime_key) == runtime_key


@pytest.mark.parametrize("definition, config_builder", FAMILIES)
def test_saved_checkpoint_uses_source_layout_and_excludes_dense_vision_tower(
    tmp_path, monkeypatch, definition, config_builder
):
    config = config_builder()
    source = tmp_path / "source"
    _prepare_source(definition, config, source)
    model, inputs = _quantize(definition, source, monkeypatch)
    expected = _logits(model.model, inputs)

    output = tmp_path / "quantized"
    model.save(str(output))

    keys = _saved_keys(output)
    # (a) No Transformers 5 runtime prefixes; SGLang cannot map them.
    assert not [key for key in keys if key.startswith(("model.language_model.", "model.visual."))]
    assert "model.layers.0.mlp.gate_proj.qweight" in keys
    assert "model.layers.0.mlp.gate_proj.g_idx" in keys
    assert "lm_head.weight" in keys
    # The vision tower stays dense under the source-layout prefix.
    assert "visual.blocks.0.attn.qkv.weight" in keys
    assert not [key for key in keys if key.startswith("visual.") and key.endswith(".qweight")]

    # Transformers' own save_pretrained is the independent layout oracle.
    from transformers import Qwen2_5_VLConfig as HfQwen2_5_VLConfig
    from transformers import Qwen2_5_VLForConditionalGeneration as HfQwen2_5_VLForConditionalGeneration
    from transformers import Qwen2VLConfig as HfQwen2VLConfig
    from transformers import Qwen2VLForConditionalGeneration as HfQwen2VLForConditionalGeneration

    oracle_classes = {
        Qwen2_5_VLQModel: (HfQwen2_5_VLConfig, HfQwen2_5_VLForConditionalGeneration),
        Qwen2VLQModel: (HfQwen2VLConfig, HfQwen2VLForConditionalGeneration),
    }
    hf_config_class, hf_model_class = oracle_classes[definition]
    hf_directory = tmp_path / "transformers-oracle"
    hf_model_class(hf_config_class.from_dict(config.to_dict())).save_pretrained(str(hf_directory))
    source_keys = _saved_keys(hf_directory)
    assert _prefixes(keys) == _prefixes(source_keys)
    assert {key for key in keys if key.startswith("visual.")} == {
        key for key in source_keys if key.startswith("visual.")
    }

    # (b) Both metadata files declare the dense vision tower for the GPTQ
    # loaders that read `-:` rules.
    for filename in ("config.json", "quantize_config.json"):
        dynamic = _quantization_payload(output, filename).get("dynamic") or {}
        assert VISION_DYNAMIC_RULE in dynamic, f"{filename}: missing dense vision-tower rule: {dynamic}"
        raw_rule = VISION_DYNAMIC_RULE[2:]
        assert pcre.match(raw_rule, "visual.blocks.0.attn.qkv")
        assert pcre.match(raw_rule, "visual.merger.mlp.0")
        assert not pcre.match(raw_rule, "model.layers.0.mlp.gate_proj")

    # (c) The source-layout checkpoint round-trips through GPT-QModel and
    # through plain HF with the same logits.
    reloaded = GPTQModel.load(
        str(output),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    torch.testing.assert_close(_logits(reloaded.model, inputs), expected, atol=0, rtol=0)

    pytest.importorskip("optimum")
    from transformers import AutoModelForImageTextToText

    hf_model = AutoModelForImageTextToText.from_pretrained(
        str(output),
        dtype=torch.float16,
        attn_implementation="eager",
    )
    torch.testing.assert_close(_logits(hf_model, inputs), expected, atol=0, rtol=0)


def test_definition_without_checkpoint_hooks_saves_runtime_layout(tmp_path, monkeypatch):
    """Control: the new definition hooks are what change the saved layout."""

    config = _qwen2_5_vl_config()
    source = tmp_path / "source"
    _prepare_source(Qwen2_5_VLQModel, config, source)
    model, inputs = _quantize(Qwen2_5_VLQModel, source, monkeypatch)
    expected = _logits(model.model, inputs)

    # Shadow both definition hooks, as a definition without the fix would be.
    model.checkpoint_key_for_save = None
    model.prepare_quantize_config_for_save = None
    control = tmp_path / "control"
    model.save(str(control))

    keys = _saved_keys(control)
    assert [key for key in keys if key.startswith("model.language_model.layers.")]
    assert [key for key in keys if key.startswith("model.visual.blocks.")]
    assert not [key for key in keys if key.startswith("visual.")]
    assert not [key for key in keys if key.startswith("model.layers.")]

    for filename in ("config.json", "quantize_config.json"):
        dynamic = _quantization_payload(control, filename).get("dynamic") or {}
        assert not [pattern for pattern in dynamic if pattern.startswith("-:") and "visual" in pattern]

    # The reverse path still accepts the runtime layout this control wrote.
    reloaded = GPTQModel.load(
        str(control),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    torch.testing.assert_close(_logits(reloaded.model, inputs), expected, atol=0, rtol=0)
