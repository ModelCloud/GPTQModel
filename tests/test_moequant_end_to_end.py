# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Tiny Qwen3-MoE end-to-end coverage for MoEQuant GPTQ-AGQ and AWQ-EBSS."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from gptqmodel import BACKEND, CPTCConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeConfig
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.config import (
    CalibrationConfig,
    EBSSConfig,
    MoEQuantConfig,
)


pytestmark = [pytest.mark.cpu]


_TEXTS = [
    "tiny moe calibration sample one with enough tokens to survive minimum length filtering and trigger expert routing",
    "tiny moe calibration sample two with repeated expert words to exercise the moe quantization smoke path cleanly",
    "another synthetic calibration example that is intentionally verbose so token filtering does not remove it",
] * 2


def _build_tiny_fixture(model_dir: Path) -> TokenizersBackend:
    config = Qwen3MoeConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen3MoeForCausalLM(config).save(model_dir)

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        _TEXTS,
        trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    fast_tokenizer = TokenizersBackend(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save(model_dir)
    return fast_tokenizer


def _calibration(tokenizer: TokenizersBackend):
    return [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in _TEXTS
    ]


def _assert_generates(model: GPTQModel) -> None:
    input_ids = torch.tensor([[1, 2, 3, 4]])
    output = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=2,
        # Greedy decoding may legitimately emit EOS as the first new token and
        # stop; pin the minimum length so the round-trip check does not depend
        # on the random initialisation.
        min_new_tokens=2,
        do_sample=False,
    )
    assert output.shape == (1, input_ids.shape[1] + 2)
    assert torch.isfinite(output.float()).all()


@pytest.mark.slow
def test_gptq_agq_tiny_moe_roundtrip(tmp_path: Path):
    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        moequant=MoEQuantConfig(agq=True),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=_calibration(tokenizer), batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert model.quantized
    assert model.quantize_config.moequant.agq is True

    rows = {str(row["module"]): row for row in model.quant_log}
    assert "mlp.experts.0.gate" in rows
    assert "mlp.experts.0.down" in rows

    saved = tmp_path / "agq"
    model.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantize_config.moequant.agq is True
    _assert_generates(reloaded)


@pytest.mark.slow
def test_awq_ebss_tiny_moe_roundtrip(tmp_path: Path):
    model_dir = tmp_path / "native"
    _build_tiny_fixture(model_dir)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        method=METHOD.AWQ,
        format=FORMAT.GEMM,
        offload=OffloadConfig(enabled=False),
        moequant=MoEQuantConfig(
            agq=False,
            ebss=EBSSConfig(num_sentences=2, seq_len=4, width=2, seed=0),
        ),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=None, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert model.quantized
    assert model.quantize_config.moequant.ebss is not None

    with pytest.raises(ValueError, match="requantize"):
        model.requantize(
            CalibrationConfig(dataset=None, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )

    saved = tmp_path / "ebss"
    model.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantize_config.moequant.ebss.seed == 0
    _assert_generates(reloaded)


def test_ebss_rejects_caller_dataset(tmp_path: Path):
    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        moequant=MoEQuantConfig(
            agq=False,
            ebss=EBSSConfig(num_sentences=1, seq_len=2, width=1),
        ),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    with pytest.raises(ValueError, match="do not pass"):
        model.quantize(
            CalibrationConfig(
                dataset=_calibration(tokenizer), batch_size=1, min_length=1
            ),
            backend=BACKEND.TORCH,
        )


def test_ebss_rejects_lazy_checkpoint_shell(tmp_path: Path):
    model_dir = tmp_path / "native"
    _build_tiny_fixture(model_dir)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        moequant=MoEQuantConfig(
            agq=False,
            ebss=EBSSConfig(num_sentences=1, seq_len=2, width=1),
        ),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    with pytest.raises(ValueError, match="materialized"):
        model.quantize(
            CalibrationConfig(dataset=None, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )


@pytest.mark.slow
def test_gptq_agq_changes_only_routed_expert_packing(tmp_path: Path):
    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)

    def packed(agq: bool):
        qcfg = QuantizeConfig(
            bits=4,
            group_size=32,
            desc_act=False,
            placement=PlacementConfig(device="cpu"),
            moequant=MoEQuantConfig(agq=agq) if agq else None,
        )
        model = GPTQModel.load(
            str(model_dir), quantization=qcfg, backend=BACKEND.TORCH
        )
        model.quantize(
            CalibrationConfig(
                dataset=_calibration(tokenizer), batch_size=1, min_length=1
            ),
            backend=BACKEND.TORCH,
        )
        expert = model.model.get_submodule(
            "model.layers.0.mlp.experts.0.gate"
        )
        dense = model.model.get_submodule("model.layers.0.self_attn.q")
        return (
            expert.qweight.detach().clone(),
            dense.qweight.detach().clone(),
        )

    agq_expert, agq_dense = packed(True)
    plain_expert, plain_dense = packed(False)

    assert not torch.equal(agq_expert, plain_expert)
    assert torch.equal(agq_dense, plain_dense)


@pytest.mark.slow
def test_cptc_yaqa_tiny_moe_roundtrip(tmp_path: Path):
    """CPTC YAQA must skip the dense-MLP branch a sparse layer does not have.

    ``simple_layer_modules`` lists both layouts of the ``mlp:moe:?`` block. A
    fully sparse layer has no ``mlp.gate``, so the sketch collector used to
    raise ``AttributeError`` from ``get_submodule`` before reaching the routed
    experts.
    """

    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)
    qcfg = CPTCConfig(
        bits=4, trellis_depth=8, yaqa=True, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu")
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=_calibration(tokenizer), batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert model.quantized

    modules = {str(row["module"]) for row in model.quant_log}
    assert any("experts.0" in name for name in modules), modules
    assert not any(name.endswith(".mlp.gate") for name in modules), modules

    saved = tmp_path / "cptc"
    model.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantize_config.yaqa is True
    _assert_generates(reloaded)
