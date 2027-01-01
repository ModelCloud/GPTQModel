# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Tiny Qwen3-MoE end-to-end coverage for FEED calibration augmentation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from gptqmodel import BACKEND, CheckpointConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeConfig
from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.native.mixtral.configuration_mixtral import MixtralConfig
from gptqmodel.models.ports.native.mixtral.modeling_mixtral import MixtralForCausalLM
from gptqmodel.models.ports.native.qwen2_moe.configuration_qwen2_moe import (
    Qwen2MoeConfig,
)
from gptqmodel.models.ports.native.qwen2_moe.modeling_qwen2_moe import (
    Qwen2MoeForCausalLM,
)
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import (
    Qwen3MoeConfig,
)
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeForCausalLM,
)
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import CalibrationConfig, Fallback, FeedConfig


pytestmark = [pytest.mark.cpu]


_TEXTS = [
    "tiny moe calibration sample one with enough tokens to survive minimum length filtering and trigger expert routing",
    "tiny moe calibration sample two with repeated expert words to exercise the feed quantization smoke path cleanly",
    "another synthetic calibration example that is intentionally verbose so token filtering does not remove it",
    "one more calibration sentence with a few repeated expert words and a different token mix",
] * 2


def _save_tokenizer(model_dir: Path) -> TokenizersBackend:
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


def _build_tiny_fixture(model_dir: Path) -> TokenizersBackend:
    config = Qwen3MoeConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen3MoeForCausalLM(config).save(model_dir)
    return _save_tokenizer(model_dir)


def _calibration(tokenizer: TokenizersBackend):
    return [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in _TEXTS
    ]


def _quantize(
    model_dir: Path,
    tokenizer: TokenizersBackend,
    *,
    feed: FeedConfig | None,
    fallback: Fallback | None = None,
) -> GPTQModel:
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        feed=feed,
        fallback=fallback,
        offload=OffloadConfig(path=str(model_dir.parent / 'offload')),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=_calibration(tokenizer), batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    return model


def _packed(model: GPTQModel, path: str) -> torch.Tensor:
    return model.model.get_submodule(path).qweight.detach().clone()


@pytest.mark.slow
def test_feed_tiny_qwen3_moe_end_to_end(tmp_path: Path):
    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)

    baseline = _quantize(model_dir, tokenizer, feed=None)
    tau_zero = _quantize(model_dir, tokenizer, feed=FeedConfig(tau=0))

    # A zero threshold augments nothing, so every packed tensor must match the
    # plain GPTQ baseline byte for byte.
    for name in (
        "model.layers.0.mlp.experts.0.gate",
        "model.layers.0.mlp.experts.1.up",
        "model.layers.0.mlp.experts.2.down",
        "model.layers.0.self_attn.q",
    ):
        assert torch.equal(_packed(tau_zero, name), _packed(baseline, name))
    zero_diagnostics = tau_zero.feed_diagnostics["layers"]["0:mlp.experts"]
    assert zero_diagnostics["augmented_experts"] == []
    assert zero_diagnostics["synthetic_rows"] == 0

    fed = _quantize(model_dir, tokenizer, feed=FeedConfig(tau=None, chunk_rows=8))
    diagnostics = fed.feed_diagnostics["layers"]["0:mlp.experts"]
    assert diagnostics["augmented_experts"] == [0, 1, 2, 3]
    assert diagnostics["candidate_pairs"] == 12
    assert diagnostics["target_hits"] > 0
    # The default delivers every candidate to both selected experts.
    assert diagnostics["synthetic_rows"] == diagnostics["candidate_pairs"] * 2
    assert diagnostics["zero_differences"] == 0

    # FEED changes routed experts only; dense projections keep the same bytes.
    assert torch.equal(
        _packed(fed, "model.layers.0.self_attn.q"),
        _packed(baseline, "model.layers.0.self_attn.q"),
    )
    for name in (
        "model.layers.0.mlp.experts.0.gate",
        "model.layers.0.mlp.experts.0.up",
        "model.layers.0.mlp.experts.0.down",
    ):
        assert not torch.equal(_packed(fed, name), _packed(baseline, name))

    saved = tmp_path / "feed"
    fed.save(str(saved))
    reloaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantize_config.feed == FeedConfig(tau=None, chunk_rows=8, reject_target_miss=False)
    assert reloaded.quantize_config.is_quantized_by_feed()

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


@pytest.mark.slow
def test_feed_augmented_expert_bypasses_coverage_fallback(tmp_path: Path):
    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)
    fallback = Fallback(threshold="99%")

    baseline = _quantize(model_dir, tokenizer, feed=None, fallback=fallback)
    fed = _quantize(
        model_dir,
        tokenizer,
        feed=FeedConfig(tau=None, chunk_rows=8),
        fallback=fallback,
    )

    # Every module is below 99% of total tokens, so plain GPTQ falls back to
    # RTN. FEED-augmented experts must instead keep their synthetic Hessian.
    assert not torch.equal(
        _packed(fed, "model.layers.0.mlp.experts.0.gate"),
        _packed(baseline, "model.layers.0.mlp.experts.0.gate"),
    )
    assert torch.equal(
        _packed(fed, "model.layers.0.self_attn.q"),
        _packed(baseline, "model.layers.0.self_attn.q"),
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model_type", "config_cls", "model_cls", "config_kwargs"),
    [
        (
            "qwen2_moe",
            Qwen2MoeConfig,
            Qwen2MoeForCausalLM,
            {
                "shared_expert_intermediate_size": 32,
                "moe_intermediate_size": 32,
                "num_experts": 4,
                "num_experts_per_tok": 2,
            },
        ),
        (
            "mixtral",
            MixtralConfig,
            MixtralForCausalLM,
            {"num_local_experts": 4, "num_experts_per_tok": 2},
        ),
        (
            "gpt_oss",
            GptOssConfig,
            GptOssForCausalLM,
            {
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
                "head_dim": 16,
            },
        ),
    ],
)
def test_feed_tiny_supported_model_families(tmp_path: Path, model_type, config_cls, model_cls, config_kwargs):
    model_dir = tmp_path / model_type
    config = config_cls(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        **config_kwargs,
    )
    model_cls(config).save(model_dir)
    tokenizer = _save_tokenizer(model_dir)

    fed = _quantize(model_dir, tokenizer, feed=FeedConfig(tau=None, chunk_rows=8))
    assert fed.quantized
    diagnostics = fed.feed_diagnostics["layers"]["0:mlp.experts"]
    assert diagnostics["model_type"] == model_type
    assert diagnostics["augmented_experts"] == [0, 1, 2, 3]
    assert diagnostics["candidate_pairs"] == 12
    assert diagnostics["synthetic_rows"] == diagnostics["candidate_pairs"] * 2


def test_feed_rejects_checkpoint_before_calibration(tmp_path):
    model_dir = tmp_path / "native"
    tokenizer = _build_tiny_fixture(model_dir)
    qcfg = QuantizeConfig(
        feed=FeedConfig(tau=None),
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(path=str(tmp_path / 'offload')),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)
    checkpoint = tmp_path / "checkpoint"

    with pytest.raises(NotImplementedError, match="FEED.*checkpoint"):
        model.quantize(
            CalibrationConfig(dataset=_calibration(tokenizer), min_length=1),
            checkpoint=CheckpointConfig(path=checkpoint, interval="subset:1"),
            backend=BACKEND.TORCH,
        )
    assert not checkpoint.exists()
    assert not model.quantized


def test_feed_rejects_unsupported_model_before_preparing_calibration(tmp_path):
    config = LlamaConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
    )
    model_dir = tmp_path / "native"
    LlamaForCausalLM(config).save(model_dir)
    _save_tokenizer(model_dir)
    qcfg = QuantizeConfig(feed=FeedConfig(tau=None), placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=BACKEND.TORCH)

    def calibration_rows():
        pytest.fail("unsupported FEED models must be rejected before reading calibration")
        yield {}

    with pytest.raises(ValueError, match="FEED: unsupported model_type `llama`"):
        model.quantize(CalibrationConfig(dataset=calibration_rows(), min_length=1), backend=BACKEND.TORCH)
