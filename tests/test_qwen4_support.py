# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 / Qwen4-35B-A3B support.

These tests cover the experimental checkpoint layout that predated the public Qwen4 release.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel, QuantizeConfig
from gptqmodel.models import auto
from gptqmodel.models.definitions.qwen4 import (
    QWEN4_35B_A3B_INDEXER_CONFIG,
    QWEN4_35B_A3B_LAYER_PATTERN,
    QWEN4_35B_A3B_TEXT_CONFIG,
    QWEN4_35B_EOS_TOKEN_ID,
    QWEN4_35B_MAX_POSITION_EMBEDDINGS,
    QWEN4_35B_VOCAB_SIZE,
    Qwen4MoeQModel,
    Qwen4QModel,
    Qwen4TextQModel,
    is_qwen4_35b_a3b_config,
    is_qwen4_text_only_config,
    qwen4_35b_a3b_text_config,
)
from gptqmodel.models.definitions.qwen4_exp import Qwen4ExpQModel, Qwen4ExpTextQModel
from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from gptqmodel.models.ports.native.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
from gptqmodel.quantization import CalibrationConfig


pytestmark = [pytest.mark.cpu]

_TEXTS = [
    "tiny qwen four calibration sample one with enough tokens to survive length filtering and route experts",
    "tiny qwen four calibration sample two with repeated expert words to exercise the sparse path cleanly",
    "another synthetic calibration example that is intentionally verbose so token filtering does not remove it",
] * 2


def _tiny_text_config() -> Qwen4ExpTextConfig:
    """A tiny model with the leaked topology: 3 GDN + 1 QSA, PLE at layer 2."""

    return qwen4_35b_a3b_text_config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=2,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[2],
        ple_embed_dim=16,
        ple_conv_kernel_size=2,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=2,
        eos_token_id=2,
    )


def _save_tokenizer(path: Path) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        _TEXTS,
        trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast.save_pretrained(path)
    return fast


def _build_checkpoint(path: Path, config: Qwen4ExpTextConfig | None = None):
    config = config or _tiny_text_config()
    model = Qwen4ExpForCausalLM(config)
    model.save_pretrained(path)
    tokenizer = _save_tokenizer(path)
    return config, tokenizer


def _calibration(tokenizer: PreTrainedTokenizerFast):
    rows = []
    for text in _TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        rows.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return rows


def test_leaked_35b_a3b_constants_are_complete():
    assert QWEN4_35B_A3B_TEXT_CONFIG["hidden_size"] == 2048
    assert QWEN4_35B_A3B_TEXT_CONFIG["num_hidden_layers"] == 40
    assert QWEN4_35B_A3B_TEXT_CONFIG["num_attention_heads"] == 16
    assert QWEN4_35B_A3B_TEXT_CONFIG["num_key_value_heads"] == 2
    assert QWEN4_35B_A3B_TEXT_CONFIG["head_dim"] == 256
    assert QWEN4_35B_A3B_TEXT_CONFIG["num_experts"] == 256
    assert QWEN4_35B_A3B_TEXT_CONFIG["num_experts_per_tok"] == 8
    assert QWEN4_35B_A3B_TEXT_CONFIG["moe_intermediate_size"] == 512
    assert QWEN4_35B_A3B_TEXT_CONFIG["shared_expert_intermediate_size"] == 512
    assert QWEN4_35B_A3B_TEXT_CONFIG["ple_layer_ids"] == [2]
    assert QWEN4_35B_A3B_INDEXER_CONFIG == {
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
    }
    assert QWEN4_35B_A3B_LAYER_PATTERN == ("linear_attention",) * 3 + ("full_attention",)
    assert QWEN4_35B_MAX_POSITION_EMBEDDINGS == 1_048_576
    assert QWEN4_35B_VOCAB_SIZE == 248_320
    assert QWEN4_35B_EOS_TOKEN_ID == 248_044


def test_leaked_35b_a3b_config_builds_without_weights():
    config = qwen4_35b_a3b_text_config()

    assert config.model_type == "qwen4_exp_text"
    assert config.hidden_size == 2048
    assert config.num_hidden_layers == 40
    assert config.num_experts == 256
    assert config.num_experts_per_tok == 8
    assert config.ple_layer_ids == [2]
    assert config.indexer_budget == 2048
    assert config.max_position_embeddings == 1_048_576
    assert (
        config.layer_types
        == [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ]
        * 10
    )
    assert is_qwen4_35b_a3b_config(config)


def test_qwen4_aliases_and_text_only_dispatch():
    assert auto.MODEL_MAP["qwen4"] is Qwen4QModel
    assert auto.MODEL_MAP["qwen4_text"] is Qwen4TextQModel
    assert auto.MODEL_MAP["qwen4_moe"] is Qwen4MoeQModel
    assert auto.MODEL_MAP["qwen4_dense"] is Qwen4QModel

    text_config = SimpleNamespace(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForCausalLM"],
    )
    assert is_qwen4_text_only_config(text_config) is True

    multimodal_config = SimpleNamespace(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForConditionalGeneration"],
    )
    assert is_qwen4_text_only_config(multimodal_config) is False

    assert auto.select_model_definition("qwen4_exp", text_config) is Qwen4ExpTextQModel
    assert auto.select_model_definition("qwen4_exp", multimodal_config) is Qwen4ExpQModel
    assert auto.select_model_definition("qwen4", SimpleNamespace(model_type="qwen4")) is Qwen4QModel
    assert (
        auto.select_model_definition("qwen4_exp_text", SimpleNamespace(model_type="qwen4_exp_text"))
        is Qwen4ExpTextQModel
    )

    # The leaked checkpoint can declare the composite generation class while
    # shipping only the text tower. The exact 35B-A3B shape wins.
    leaked_composite = SimpleNamespace(
        model_type="qwen4_exp",
        text_config=qwen4_35b_a3b_text_config(),
        architectures=["Qwen4ExpForConditionalGeneration"],
    )
    assert is_qwen4_text_only_config(leaked_composite) is True
    assert auto.select_model_definition("qwen4_exp", leaked_composite) is Qwen4ExpTextQModel


def test_qwen4_module_tree_covers_gdn_qsa_and_256_experts():
    modules = Qwen4ExpTextQModel.simple_layer_modules(
        SimpleNamespace(num_experts=256),
        SimpleNamespace(dynamic=None),
    )
    flat = {name for block in modules for name in block}

    assert "self_attn.q_proj" in flat
    assert "self_attn.k_proj" in flat
    assert "self_attn.v_proj" in flat
    assert "self_attn.o_proj" in flat
    assert "linear_attn.in_proj_qkv" in flat
    assert "linear_attn.in_proj_z" in flat
    assert "linear_attn.out_proj" in flat
    assert "mlp.shared_expert.gate_proj" in flat
    assert "mlp.shared_expert.up_proj" in flat
    assert "mlp.shared_expert.down_proj" in flat
    for expert in (0, 7, 255):
        assert f"mlp.experts.{expert}.gate_proj" in flat
        assert f"mlp.experts.{expert}.up_proj" in flat
        assert f"mlp.experts.{expert}.down_proj" in flat

    captured = {
        name
        for block in Qwen4ExpTextQModel.full_layer_modules(
            SimpleNamespace(num_experts=256),
            include_capture_only=True,
        )
        for name in block
    }
    for name in (
        "self_attn.indexer.index_qk_proj:!",
        "self_attn.indexer.q_layernorm:!",
        "self_attn.indexer.k_layernorm:!",
        "linear_attn.conv1d:!",
        "linear_attn.in_proj_b:!",
        "linear_attn.in_proj_a:!",
        "linear_attn.norm:!",
        "mlp.gate:!",
        "mlp.shared_expert_gate:!",
    ):
        assert name in captured


def test_composite_text_config_selects_and_loads_causal_lm(tmp_path: Path):
    text_dir = tmp_path / "text"
    tokenizer_dir = tmp_path / "tokenizer"
    config, _ = _build_checkpoint(text_dir)
    _save_tokenizer(tokenizer_dir)

    payload = json.loads((text_dir / "config.json").read_text())
    outer = Qwen4ExpConfig(text_config=payload).to_dict()
    outer["model_type"] = "qwen4_exp"
    outer["architectures"] = ["Qwen4ExpForCausalLM"]
    composite_dir = tmp_path / "composite"
    composite_dir.mkdir()
    (composite_dir / "config.json").write_text(json.dumps(outer))
    for name in ("model.safetensors", "generation_config.json"):
        source = text_dir / name
        if source.exists():
            (composite_dir / name).write_bytes(source.read_bytes())

    assert auto.check_and_get_model_definition(str(composite_dir)) is Qwen4ExpTextQModel

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir))
    model = GPTQModel.load(str(composite_dir), backend=BACKEND.TORCH, device="cpu", tokenizer=tokenizer)
    assert isinstance(model.model, Qwen4ExpForCausalLM)
    assert model.model.config.model_type == "qwen4_exp_text"


@pytest.mark.slow
def test_synthetic_qwen4_35b_a3b_quantizes_and_round_trips(tmp_path: Path):
    model_dir = tmp_path / "source"
    _, tokenizer = _build_checkpoint(model_dir)

    quantize_config = QuantizeConfig(bits=4, group_size=32, desc_act=False, device="cpu")
    model = GPTQModel.load(
        str(model_dir),
        quantize_config=quantize_config,
        backend=BACKEND.TORCH,
    )
    model.quantize(
        CalibrationConfig(dataset=_calibration(tokenizer), batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert model.quantized

    rows = {str(row["module"]): row for row in model.quant_log}
    assert "self_attn.q_proj" in rows
    assert "linear_attn.in_proj_qkv" in rows
    assert "mlp.experts.0.gate_proj" in rows
    assert "mlp.shared_expert.down_proj" in rows

    saved = tmp_path / "quantized"
    model.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, device="cpu")
    assert reloaded.quantized

    input_ids = torch.tensor([[1, 2, 3, 4]])
    output = reloaded.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=2,
        min_new_tokens=2,
        do_sample=False,
    )
    assert output.shape == (1, input_ids.shape[1] + 2)
    assert torch.isfinite(output.float()).all()


@pytest.mark.parametrize("dimensions", [
    {"layers_hidden": 6, "vocab": 128, "attention_heads": 4, "key_value_heads": 2},
    {"num_hidden_layers": 6, "vocab_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2},
])
def test_custom_attention_interval_survives_config_roundtrip(tmp_path, dimensions):
    config = qwen4_35b_a3b_text_config(
        **dimensions, hidden_size=64, moe_intermediate_size=16, shared_expert_intermediate_size=24,
        full_attention_interval=3, eos_token_id=2,
    )
    config.save_pretrained(tmp_path)
    restored = Qwen4ExpTextConfig.from_pretrained(tmp_path)
    wire = json.loads((tmp_path / "config.json").read_text())
    assert (wire["num_hidden_layers"], wire["vocab_size"]) == (6, 128)
    assert (wire["num_attention_heads"], wire["num_key_value_heads"]) == (4, 2)
    assert {"layers_hidden", "vocab", "attention_heads", "key_value_heads"}.isdisjoint(wire)
    assert (restored.attention_heads, restored.key_value_heads) == (4, 2)
    assert (restored.layers_hidden, restored.vocab, restored.hidden_size) == (6, 128, 64)
    assert (restored.moe_intermediate_size, restored.shared_expert_intermediate_size) == (16, 24)
    assert restored.layer_types == ["linear_attention", "linear_attention", "indexed_attention"] * 2


@pytest.mark.parametrize("interval", [0, -2])
def test_invalid_attention_interval_rejected(interval):
    with pytest.raises(ValueError, match="full_attention_interval"):
        qwen4_35b_a3b_text_config(full_attention_interval=interval)
