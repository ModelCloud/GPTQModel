# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for #4196 and #6190.

Producer exclusions (`modules_to_not_convert`, llm-compressor `ignore`) used to
be translated into `dynamic` rules that either kept llm-compressor's `re:`
prefix (so they never matched) or only matched a module ending with the entry
(so parent names did not exclude their children).  The AWQ export also wrote
`pcre.escape`d runtime exclusions, which substring-matching consumers such as
vLLM never skip.  Regex `-:` rules were written verbatim for the same reason;
the save path now resolves them to the concrete dense module names.
"""

import json

import pcre
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization import AWQConfig
from gptqmodel.quantization.config import (
    METHOD,
    QuantizeConfig,
    _dynamic_exclusion_patterns,
    _external_exclusion_dynamic_pattern,
)


RUNTIME_RULE = r"-:model\.layers\.3\.mlp\.experts\.17\.down_proj"


def _matches(pattern, module_name):
    return pcre.compile(pattern).match(module_name) is not None


def _vllm_skips(module_name, patterns):
    """Mirror vLLM's `is_layer_skipped_awq` substring check."""

    return any(pattern in module_name for pattern in patterns)


def _calibration_texts(count=8):
    return [
        " ".join(["the quick brown fox jumps over the lazy dog"] * (1 + index % 3))
        for index in range(count)
    ]


def _tiny_llama_checkpoint(tmp_path):
    torch.manual_seed(0)
    source = tmp_path / "tiny-llama"
    source.mkdir()
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    LlamaForCausalLM(config).save_pretrained(source)

    specials = ["<s>", "</s>", "<unk>", "<pad>"]
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(specials)
    tokenizer.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog"] * 20,
        trainer=trainers.WordLevelTrainer(special_tokens=specials, vocab_size=128),
    )
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>").save_pretrained(source)
    return source


def test_re_prefix_is_stripped_and_regex_kept():
    pattern = _external_exclusion_dynamic_pattern(r"re:.*mlp\.gate$")

    assert pattern == r".*mlp\.gate$"
    assert _matches(pattern, "model.layers.0.mlp.gate")
    assert not _matches(pattern, "model.layers.0.mlp.gate_proj")


@pytest.mark.parametrize(
    "entry,matches,not_matches",
    [
        (
            "down_proj",
            ("down_proj", "model.layers.0.mlp.down_proj"),
            ("down_proj_extra", "model.layers.0.mlp.down_proj_extra"),
        ),
        (
            "visual",
            ("visual", "model.visual", "model.visual.blocks.0.attn.qkv"),
            ("model.visualize.qkv",),
        ),
        (
            "model.layers.0.",
            ("model.layers.0", "model.layers.0.mlp.down_proj"),
            ("model.layers.01.mlp.down_proj", "model.layers.0x.mlp.down_proj"),
        ),
    ],
)
def test_plain_names_match_module_boundaries_and_children(entry, matches, not_matches):
    pattern = _external_exclusion_dynamic_pattern(entry)

    assert pattern is not None
    for module_name in matches:
        assert _matches(pattern, module_name), module_name
    for module_name in not_matches:
        assert not _matches(pattern, module_name), module_name


def test_regex_entries_are_kept_verbatim():
    assert _external_exclusion_dynamic_pattern(r"model\.layers\.1\..*") == r"model\.layers\.1\..*"


def test_glob_entries_fall_back_to_a_module_boundary():
    pattern = _external_exclusion_dynamic_pattern("*.mlp.down_proj")

    assert pattern is not None
    assert _matches(pattern, "model.layers.0.mlp.down_proj")


def test_llm_compressor_ignore_regex_excludes_module():
    config = QuantizeConfig.from_quant_config(
        {
            "quant_method": "gptq",
            "bits": 4,
            "sym": True,
            "ignore": ["lm_head", r"re:.*mlp\.gate$"],
        }
    )

    assert config.dynamic_get("lm_head") is False
    assert config.dynamic_get("model.layers.0.mlp.gate") is False
    assert config.dynamic_get("model.layers.0.mlp.up_proj") is not False


def test_parent_module_name_excludes_children():
    config = QuantizeConfig.from_quant_config(
        {
            "quant_method": "awq",
            "bits": 4,
            "zero_point": True,
            "version": "gemm",
            "modules_to_not_convert": ["visual"],
        }
    )

    assert config.dynamic_get("model.visual.blocks.0.attn.qkv") is False
    assert config.dynamic_get("visual") is False
    assert config.dynamic_get("model.visualize.qkv") is not False


def test_awq_export_uses_plain_names_for_runtime_exclusions():
    config = AWQConfig(bits=4, group_size=128, dynamic={RUNTIME_RULE: {}})
    config._runtime_dynamic_exclusions = {RUNTIME_RULE}

    exported = config.to_dict()["modules_to_not_convert"]

    assert exported == ["model.layers.3.mlp.experts.17.down_proj"]
    assert _vllm_skips("model.layers.3.mlp.experts.17.down_proj", exported)
    assert _dynamic_exclusion_patterns(config.dynamic) == exported


def test_awq_export_unescapes_literal_re_module_names():
    config = QuantizeConfig.from_quant_config(
        {
            "quant_method": "awq",
            "bits": 4,
            "zero_point": True,
            "version": "gemm",
            "ignore": [r"re:model\.layers\.0\.down_proj"],
        }
    )

    exported = config.to_dict()["modules_to_not_convert"]

    assert exported == ["model.layers.0.down_proj"]
    assert config.dynamic_get("model.layers.0.down_proj") is False


def test_awq_export_drops_re_prefix_and_round_trips():
    payload = {
        "quant_method": "awq",
        "bits": 4,
        "zero_point": True,
        "version": "gemm",
        "modules_to_not_convert": ["visual", r"re:.*mlp\.gate$"],
    }
    config = QuantizeConfig.from_quant_config(payload)

    exported = config.to_dict()["modules_to_not_convert"]

    assert exported == ["visual", r".*mlp\.gate$"]
    assert all(not pattern.startswith("re:") for pattern in exported)

    reloaded = QuantizeConfig.from_quant_config(config.to_dict())

    assert reloaded.dynamic_get("model.visual.blocks.0.attn.qkv") is False
    assert reloaded.dynamic_get("model.layers.0.mlp.gate") is False


def test_awq_regex_dynamic_exclusion_is_not_exported_without_a_model():
    pattern = r"-:.*\.1\.self_attn\..*"
    config = AWQConfig(bits=4, group_size=32, dynamic={pattern: {}})

    payload = config.to_dict()

    assert "modules_to_not_convert" not in payload
    assert payload["dynamic"] == {pattern: {}}


def test_awq_unresolved_regex_omits_the_whole_mirror():
    config = AWQConfig(
        bits=4,
        group_size=32,
        dynamic={
            "-:model.layers.1.mlp.gate_proj": {},
            r"-:.*\.1\.self_attn\..*": {},
        },
    )

    payload = config.to_dict()

    # A partial list would still disable vLLM's dense-layer autodetection.
    assert "modules_to_not_convert" not in payload


def test_non_awq_regex_dynamic_exclusion_keeps_no_awq_mirror():
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        method=METHOD.GPTQ,
        dynamic={r"-:.*\.1\.self_attn\..*": {}},
    )

    assert "modules_to_not_convert" not in config.to_dict()


@pytest.mark.cpu
@pytest.mark.integration
def test_awq_regex_dynamic_exclusion_resolves_to_dense_modules_on_save(tmp_path):
    source = _tiny_llama_checkpoint(tmp_path)
    pattern = r"-:.*\.1\.self_attn\..*"
    positive = "+:model.layers.0.mlp.up"
    excluded = [
        "model.layers.1.self_attn.q",
        "model.layers.1.self_attn.k",
        "model.layers.1.self_attn.v",
        "model.layers.1.self_attn.out",
    ]
    qcfg = AWQConfig(
        bits=4,
        group_size=32,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        dynamic={pattern: {}, positive: {}},
    )
    model = GPTQModel.load(
        str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.AWQ_TORCH,
    )
    model.quantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2, min_length=1),
        backend=BACKEND.AWQ_TORCH,
    )

    for name in excluded:
        assert not isinstance(model.model.get_submodule(name), BaseQuantLinear)
    assert isinstance(
        model.model.get_submodule("model.layers.0.mlp.up"), BaseQuantLinear
    )

    destination = tmp_path / "quantized"
    model.save(str(destination))

    for filename in ("quantize_config.json", "config.json"):
        payload = json.loads((destination / filename).read_text(encoding="utf-8"))
        saved = payload.get("quantization_config", payload)
        exported = saved["modules_to_not_convert"]

        assert set(exported) == set(excluded)
        assert all(".*" not in entry and "\\" not in entry for entry in exported)
        assert saved["dynamic"][pattern] == {}
        assert saved["dynamic"][positive] == {}
        assert all(_vllm_skips(name, exported) for name in excluded)
        assert not _vllm_skips("model.layers.0.mlp.up", exported)

    restored = GPTQModel.load(
        str(destination),
        placement=PlacementConfig(device="cpu"),
        backend=BACKEND.AWQ_TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    for name in excluded:
        assert not isinstance(restored.model.get_submodule(name), BaseQuantLinear)
    assert isinstance(
        restored.model.get_submodule("model.layers.0.mlp.up"), BaseQuantLinear
    )
    with torch.inference_mode():
        logits = restored.model(input_ids=torch.tensor([[4, 5, 6, 7]])).logits
    assert torch.isfinite(logits).all()
