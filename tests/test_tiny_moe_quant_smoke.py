# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tiny end-to-end MoE quantization smoke coverage.

This test intentionally avoids the large on-disk MoE fixtures used elsewhere in
the suite. It builds a one-layer Qwen3 MoE model and a tiny local tokenizer in
temporary directories, then runs the real GPTQ save/load/quantize/save/reload
flow against that fixture.

The goal is not kernel benchmarking or quality evaluation. The goal is a cheap
regression guard for the MoE lifecycle:
1. native HF MoE model can be loaded through GPT-QModel
2. MoE routing override can drive expert quantization
3. the quantized checkpoint can be reloaded
4. every expert gate/up/down projection is exported as a quantized linear
"""

import logging
import os
import string
from pathlib import Path


# Keep the smoke test on CPU so it stays small and works on CPU-only runners.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig
from gptqmodel.looper.awq_processor import AWQProcessor, _AWQScaleGroupError
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.config import ExpertsRoutingOverride, MoEConfig
from gptqmodel.utils.tensor_layout import assert_model_tensors_contiguous


pytestmark = [pytest.mark.cpu, pytest.mark.slow]


_CALIBRATION_TEXTS = [
    "tiny moe calibration sample one with enough tokens to survive minimum length filtering and trigger expert routing",
    "tiny moe calibration sample two with repeated expert words to exercise the moe quantization smoke path cleanly",
    "another synthetic calibration example that is intentionally verbose so token filtering does not remove it",
] * 2


def _build_local_tokenizer(model_dir: Path) -> PreTrainedTokenizerFast:
    """Persist a minimal tokenizer because the GPT-QModel `load()` path expects local tokenizer files."""

    # Byte-level BPE: unlike a WordLevel model, it keeps encoding arbitrary
    # text after save/load, so the loader's tokenizer usability probe (#6361)
    # sees a real tokenizer. The ASCII alphabet keeps every id inside the
    # 128-row embedding these fixtures build.
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        _CALIBRATION_TEXTS,
        trainer=trainers.BpeTrainer(
            vocab_size=128,
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
            initial_alphabet=sorted(set(string.printable)),
        ),
    )

    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(model_dir)
    return fast_tokenizer


def _build_tiny_qwen3_moe_fixture(
    model_dir: Path,
    *,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 32,
    num_hidden_layers: int = 1,
    mlp_only_layers: tuple[int, ...] = (),
) -> tuple[Qwen3MoeConfig, PreTrainedTokenizerFast]:
    """Save a tiny native HF MoE checkpoint that still exercises the real qwen3_moe path.

    Qwen3Moe is the lightest native MoE family available in this repo's test
    dependencies because it does not carry Qwen2 MoE's large shared-expert
    default weights.
    """

    config = Qwen3MoeConfig(
        num_hidden_layers=num_hidden_layers,
        mlp_only_layers=list(mlp_only_layers),
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=moe_intermediate_size,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )

    model = Qwen3MoeForCausalLM(config)
    model.save_pretrained(model_dir)
    tokenizer = _build_local_tokenizer(model_dir)
    return config, tokenizer


def _build_calibration_dataset(tokenizer: PreTrainedTokenizerFast) -> list[dict[str, object]]:
    """Return the exact calibration shape accepted by prepare_calibration_dataset()."""

    dataset = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        dataset.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return dataset


def test_tiny_qwen3_moe_quantization_smoke(tmp_path: Path):
    """Quantize and reload a tiny local MoE model, then assert all expert projections are quantized."""

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"

    config, tokenizer = _build_tiny_qwen3_moe_fixture(model_dir)
    calibration = _build_calibration_dataset(tokenizer)

    quantize_config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        device="cpu",
        moe=MoEConfig(routing=ExpertsRoutingOverride()),
    )

    model = GPTQModel.load(
        str(model_dir),
        quantize_config=quantize_config,
        backend=BACKEND.TORCH,
    )
    assert_model_tensors_contiguous(model.model, label="post-load")
    model.quantize(
        CalibrationConfig(
            dataset=calibration,
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    # Kernels and the P2P peer-copy path both assume contiguous weights; a
    # packing step that left a strided view behind would silently take the slow
    # path or corrupt a raw byte copy.
    assert_model_tensors_contiguous(model.model, label="post-quantize")
    model.save(quantized_dir)

    quantized_model = GPTQModel.load(
        str(quantized_dir),
        backend=BACKEND.TORCH,
        device="cpu",
    )
    assert_model_tensors_contiguous(quantized_model.model, label="post-reload")

    # Assert the full expert set was quantized, not just whichever experts the
    # natural router happened to hit in this tiny calibration sample.
    modules = dict(quantized_model.named_modules())
    expected_quantized = config.num_experts * 3
    quantized_expert_modules = []

    for expert_index in range(config.num_experts):
        for suffix in ("gate_proj", "up_proj", "down_proj"):
            module_name = f"model.model.layers.0.mlp.experts.{expert_index}.{suffix}"
            module = modules[module_name]
            assert isinstance(module, TorchLinear), module_name
            quantized_expert_modules.append(module_name)

    assert len(quantized_expert_modules) == expected_quantized
    assert quantized_model.quantize_config.meta_get("moe")["routing"]["class"] == "ExpertsRoutingOverride"


@pytest.mark.parametrize(("method", "checkpoint_format"), [
    (METHOD.GPTQ, FORMAT.GPTQ),
    (METHOD.AWQ, FORMAT.GEMM),
], ids=["gptq", "awq"])
def test_tiny_qwen3_moe_quantizes_dense_and_sparse_mlps(tmp_path, method, checkpoint_format):
    model_dir = tmp_path / "native"
    config, tokenizer = _build_tiny_qwen3_moe_fixture(model_dir, num_hidden_layers=2, mlp_only_layers=(0,))
    quantize_config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        device="cpu",
        method=method,
        format=checkpoint_format,
        moe=MoEConfig(routing=ExpertsRoutingOverride()),
    )
    model = GPTQModel.load(str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=_build_calibration_dataset(tokenizer)[:2], batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    dense, sparse = model.model.model.layers
    projections = {"gate_proj", "up_proj", "down_proj"}
    assert {name for name, module in dense.mlp.named_modules() if isinstance(module, BaseQuantLinear)} == projections
    assert {name for name, module in sparse.mlp.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"experts.{index}.{projection}" for index in range(config.num_experts) for projection in projections
    }


def test_tiny_qwen3_moe_awq_routing_override_scales_every_expert(tmp_path: Path, monkeypatch, caplog):
    """#4151: all-expert calibration must keep AWQ scaling on expert gate/up groups."""

    model_dir = tmp_path / "native"
    config, tokenizer = _build_tiny_qwen3_moe_fixture(
        model_dir,
        num_experts=32,
        num_experts_per_tok=1,
        moe_intermediate_size=64,
    )
    calibration = _build_calibration_dataset(tokenizer)
    # Native top-1 over these few tokens cannot route to all 32 experts; the
    # override is what makes every expert feature observable.
    assert config.num_experts == 32
    assert config.num_experts_per_tok == 1

    raised = []
    original_search = AWQProcessor._search_best_scale

    def record_group_errors(self, *args, **kwargs):
        try:
            return original_search(self, *args, **kwargs)
        except _AWQScaleGroupError as exc:
            raised.append(str(exc))
            raise

    monkeypatch.setattr(AWQProcessor, "_search_best_scale", record_group_errors)

    quantize_config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        device="cpu",
        method=METHOD.AWQ,
        format=FORMAT.GEMM,
        moe=MoEConfig(routing=ExpertsRoutingOverride()),
    )
    model = GPTQModel.load(
        str(model_dir),
        quantize_config=quantize_config,
        backend=BACKEND.TORCH,
    )
    with caplog.at_level(logging.WARNING):
        model.quantize(
            CalibrationConfig(
                dataset=calibration,
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
        )

    assert raised == []
    rows = {str(row["module"]): row for row in model.quant_log}
    for expert_index in range(config.num_experts):
        for suffix in ("gate_proj", "up_proj"):
            module_name = f"mlp.experts.{expert_index}.{suffix}"
            assert module_name in rows
            # A plain-quantization fallback records "not applicable"; a real
            # AWQ scale search records the winning reconstruction loss.
            assert rows[module_name]["loss"] != "not applicable", module_name

    fallback_messages = [
        record.getMessage()
        for record in caplog.records
        if "plain-quantization fallback" in record.getMessage()
    ]
    assert fallback_messages == []
