# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for #6349: the bf16 smoothquant fold-verification bound.

A correct bf16 fold rounds the rescaled norm gain and every consumer weight, so
its logits move further than ``8 * eps * max|logits|`` on real checkpoints
(11.7% on Qwen2.5-7B, 8.0% on 1.5B). The old check rejected those correct folds
and reported a missed consumer that did not exist.

The fix keeps the strict bound for fp16/fp32 and for the determinism
precondition, and accepts a bf16 drift past the bound only when it still looks
like rounding: no argmax flips, a small relative RMS, and no isolated outlier.
The negative cases below are the important half: a functional consumer the
resolver cannot see must still be rejected.
"""

import copy
import math

import pytest
import torch
from torch import nn

from gptqmodel.quantization import protocol as protocol_module
from gptqmodel.quantization.protocol import (
    ExecutionPlan,
    ProtocolActionError,
    Rule,
    Stage,
    apply_plan_actions,
    smoothquant,
)


def _plan(pattern: str) -> ExecutionPlan:
    return ExecutionPlan(
        version=2,
        stages=(Stage(name="balance", rules=(Rule(match=pattern, actions=(smoothquant(0.5),)),)),),
    )


def _rule(pattern: str) -> Rule:
    return protocol_module._normalize_rule(Rule(match=pattern))


def _randomize_norm_bias(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.LayerNorm) and module.bias is not None:
                module.bias.copy_(torch.randn_like(module.bias) * 0.1)


def _rms_ratio(reference: torch.Tensor, actual: torch.Tensor) -> float:
    reference64 = reference.to(torch.float64)
    return ((actual.to(torch.float64) - reference64).pow(2).mean().sqrt() / reference64.pow(2).mean().sqrt()).item()


class _ReplayDelta(nn.Module):
    """Return the captured reference first, then the same output plus a drift."""

    def __init__(self, reference: torch.Tensor, delta: torch.Tensor):
        super().__init__()
        self.reference = reference
        self.delta = delta
        self.calls = 0

    def forward(self, input_ids):
        self.calls += 1
        return self.reference if self.calls == 1 else self.reference + self.delta


def _bf16_drift(
    reference: torch.Tensor,
    *,
    rms_ratio: float,
    seed: int = 0,
) -> torch.Tensor:
    """Build a dense, heavy-tailed drift shaped like accumulated bf16 rounding.

    A real bf16 fold moves most logits a little and a few rows much further:
    measured Qwen2.5 0.5B/1.5B/7B, the worst logit is 8-10x its row's RMS diff
    and is never an isolated element. Reproduce that shape with Gaussian noise,
    a sparse within-row tail, and a lognormal per-row scale, then normalise to
    the requested relative RMS. At the 7B's 2.3% RMS this lands at ~11% of
    ``max|logits|``, past the strict bound, while staying inside the bf16
    window's row-peak bounds.
    """

    reference64 = reference.to(torch.float64)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(reference.shape, generator=generator, dtype=torch.float64)
    tail = torch.randn(reference.shape, generator=generator, dtype=torch.float64) * 3.0
    tail_mask = torch.rand(reference.shape, generator=generator, dtype=torch.float64) < 0.002
    noise = torch.where(tail_mask, tail, noise)
    row_scale = torch.exp(2.4 * torch.randn(reference.shape[:-1], generator=generator, dtype=torch.float64))
    delta = noise * row_scale.unsqueeze(-1)
    delta *= (rms_ratio * reference64.pow(2).mean().sqrt()) / delta.pow(2).mean().sqrt()
    return delta.to(reference.dtype)


def _assert_replayed(
    model: nn.Module,
    reference: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> None:
    input_ids = torch.zeros(1, 1, dtype=torch.long)
    capture = protocol_module._Capture(call_args=((input_ids,), {}), call_output=reference)
    protocol_module._assert_fold_preserves_output(
        model,
        capture,
        rule=_rule(r".*\.q_proj$"),
        dtype=dtype,
        folds=["layers.0.input_layernorm"],
    )


def test_bf16_rounding_drift_past_the_old_bound_is_accepted():
    """The 7B bf16 drift shape (11% of max|logits|, 2.3% RMS) must be accepted."""

    torch.manual_seed(0)
    reference = torch.randn(4, 16, 1024) * 2.0
    delta = _bf16_drift(reference, rms_ratio=0.023)
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))  # consume the capture call

    old_limit = 1e-3 + 8.0 * float(torch.finfo(torch.bfloat16).eps) * reference.abs().max().item()
    assert protocol_module._output_max_abs_diff(reference, reference + delta) > old_limit
    assert protocol_module._output_argmax_agreement(reference, reference + delta) == 1.0
    assert _rms_ratio(reference, reference + delta) <= 0.05
    weighted, worst = protocol_module._output_drift_row_ratios(reference, reference + delta)
    assert weighted <= protocol_module._FOLD_BF16_ROW_RMS_RATIO
    assert worst <= protocol_module._FOLD_BF16_ROW_MAX_RATIO

    # Fails at origin/main with ProtocolActionError; passes with the bf16 gate.
    _assert_replayed(model, reference, dtype=torch.bfloat16)


def test_fp32_drift_stays_on_the_strict_bound():
    """The widened bf16 gate must not leak into fp32, where folds are exact."""

    torch.manual_seed(0)
    reference = torch.randn(4, 16, 1024) * 2.0
    delta = _bf16_drift(reference, rms_ratio=0.023)
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.float32)


def test_fp16_drift_stays_on_the_strict_bound():
    """fp16 folds are exact to a few 1e-3, so they keep the strict bound too."""

    torch.manual_seed(0)
    reference = torch.randn(4, 16, 1024) * 2.0
    delta = _bf16_drift(reference, rms_ratio=0.023)
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.float16)


def test_bf16_systematic_drift_is_rejected():
    """A missed consumer moves the whole output, not just a few logits."""

    torch.manual_seed(1)
    reference = torch.randn(4, 16, 1024) * 2.0
    delta = torch.randn_like(reference) * (0.3 * reference.pow(2).mean().sqrt())
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.bfloat16)


def test_isolated_logit_drift_is_rejected_by_the_row_peak_check():
    """One logit per row moved by 20% of max|logits| is not rounding noise.

    This drift keeps every threshold the bf16 window used to check: no argmax
    flip, 2.9% relative RMS, and 20% of max|logits|. Only its shape gives it
    away: a rounding drift moves most logits in a row, this moves one.
    """

    torch.manual_seed(0)
    reference = torch.randn(4, 16, 1024) * 2.0
    delta = torch.zeros_like(reference)
    flat = delta.reshape(-1, reference.shape[-1])
    columns = reference.reshape(-1, reference.shape[-1]).argmax(dim=-1)
    flat[torch.arange(flat.shape[0]), columns] = 0.2 * reference.abs().max()
    actual = reference + delta

    max_diff = protocol_module._output_max_abs_diff(reference, actual)
    max_ratio = max_diff / protocol_module._output_max_abs(reference)
    assert protocol_module._output_argmax_agreement(reference, actual) == 1.0
    assert max_ratio <= protocol_module._FOLD_BF16_MAX_RATIO
    assert _rms_ratio(reference, actual) <= protocol_module._FOLD_BF16_RMS_RATIO

    weighted, worst = protocol_module._output_drift_row_ratios(reference, actual)
    assert weighted > protocol_module._FOLD_BF16_ROW_RMS_RATIO
    assert worst > protocol_module._FOLD_BF16_ROW_MAX_RATIO

    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))
    with pytest.raises(ProtocolActionError, match="row peak/RMS"):
        _assert_replayed(model, reference, dtype=torch.bfloat16)


def test_nan_replay_is_rejected():
    """NaN comparisons are False, so a NaN drift must reach the raise path."""

    torch.manual_seed(0)
    reference = torch.randn(2, 4, 32)
    delta = torch.full_like(reference, float("nan"))
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.bfloat16)


def test_infinite_replay_is_rejected():
    torch.manual_seed(0)
    reference = torch.randn(2, 4, 32)
    delta = torch.full_like(reference, float("inf"))
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.bfloat16)


def test_chunked_relative_rms_matches_the_naive_computation(monkeypatch):
    torch.manual_seed(3)
    reference = torch.randn(3, 5, 7)
    actual = reference + 0.05 * torch.randn_like(reference)

    monkeypatch.setattr(protocol_module, "_FOLD_COMPARE_CHUNK_ELEMENTS", 4)

    got = protocol_module._output_relative_rms_diff(reference, actual)
    reference64 = reference.to(torch.float64)
    expected = (
        (actual.to(torch.float64) - reference64).pow(2).mean().sqrt() / reference64.pow(2).mean().sqrt()
    ).item()
    assert got == pytest.approx(expected, rel=1e-6)


def test_chunked_row_peak_ratios_match_the_naive_computation(monkeypatch):
    torch.manual_seed(3)
    reference = torch.randn(3, 5, 7)
    actual = reference + 0.05 * torch.randn_like(reference)
    actual[0, 1, 2] += 0.4

    monkeypatch.setattr(protocol_module, "_FOLD_COMPARE_CHUNK_ELEMENTS", 4)

    weighted, worst = protocol_module._output_drift_row_ratios(reference, actual)
    diff = (actual.to(torch.float64) - reference.to(torch.float64)).abs().reshape(-1, 7)
    row_rms = diff.pow(2).mean(dim=-1).sqrt()
    row_max = diff.amax(dim=-1)
    moved = row_rms > 0
    assert weighted == pytest.approx(float(row_max[moved].sum() / row_rms[moved].sum()), rel=1e-9)
    assert worst == pytest.approx(float((row_max[moved] / row_rms[moved]).max()), rel=1e-9)


class _ResidualReuseBlock(nn.Module):
    """The norm output is also added back functionally, with no module boundary."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden * 2, hidden)

    def forward(self, x):
        hidden = self.norm(x)
        return self.o_proj(torch.cat((x + hidden, self.proj(hidden)), dim=-1))


class _MoEBlock(nn.Module):
    """The router is a weighted consumer; the experts read the norm output directly."""

    def __init__(self, hidden: int = 16, inter: int = 32, experts: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.gate = nn.Linear(hidden, experts, bias=False)
        self.up = nn.Parameter(torch.randn(experts, hidden, inter) * 0.2)
        self.down = nn.Parameter(torch.randn(experts, inter, hidden) * 0.2)

    def forward(self, x):
        hidden = self.norm(x)
        probs = self.gate(hidden).softmax(dim=-1)
        out = torch.zeros_like(hidden)
        for index in range(self.up.shape[0]):
            gate = probs[..., index].unsqueeze(-1)
            out = out + gate * ((hidden @ self.up[index]).relu() @ self.down[index])
        return x + out


class _LeakBlock(nn.Module):
    """A functional residual leaks part of the norm output past the resolver."""

    def __init__(self, hidden: int = 16, leak: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.leak = leak

    def forward(self, x):
        hidden = self.norm(x)
        return x + self.leak * hidden + self.proj(hidden)


class _IsolatedLogitConsumer(nn.Module):
    """The norm output also drives one logit functionally, with no module boundary."""

    def __init__(self, hidden: int = 16, vocab: int = 1024, coeff: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        with torch.no_grad():
            self.norm.weight.mul_(0.05)
        self.proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.register_buffer("direction", torch.randn(hidden))
        self.coeff = coeff

    def forward(self, x):
        hidden = self.norm(x)
        logits = self.lm_head(self.proj(hidden))
        value = (hidden * self.direction).sum(dim=-1)
        logits = logits.clone()
        logits[..., 0] = logits[..., 0] + self.coeff * value
        return logits


def test_isolated_logit_consumer_is_still_rejected(monkeypatch):
    """A consumer that moves one logit must not pass as bf16 rounding.

    With the row-peak bounds disabled this fold is accepted by the previous
    bf16 window: 24% of max|logits|, 1.3% relative RMS, agreement 0.94. The
    drift is one logit per row, so the row peak/RMS is 30-32 against 4.5-4.8
    for a real fold.
    """

    torch.manual_seed(0)
    block = _IsolatedLogitConsumer().eval().to(torch.bfloat16)
    x = torch.randn(2, 16, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        before = block(x).clone()

    with monkeypatch.context() as relaxed_bounds:
        relaxed_bounds.setattr(protocol_module, "_FOLD_BF16_ROW_RMS_RATIO", math.inf)
        relaxed_bounds.setattr(protocol_module, "_FOLD_BF16_ROW_MAX_RATIO", math.inf)
        relaxed = copy.deepcopy(block)
        report = apply_plan_actions(relaxed, _plan(r"^proj$"), calibration=lambda: relaxed(x))
        assert report.applied
    with torch.no_grad():
        after = relaxed(x)
    max_ratio = protocol_module._output_max_abs_diff(before, after) / protocol_module._output_max_abs(before)
    assert max_ratio > 0.15
    assert _rms_ratio(before, after) <= protocol_module._FOLD_BF16_RMS_RATIO
    assert protocol_module._output_argmax_agreement(before, after) >= protocol_module._FOLD_BF16_ARGMAX_AGREEMENT

    with pytest.raises(ProtocolActionError, match="row peak/RMS"):
        apply_plan_actions(block, _plan(r"^proj$"), calibration=lambda: block(x))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_functional_residual_consumer_is_still_rejected(dtype):
    torch.manual_seed(0)
    block = _ResidualReuseBlock().eval()
    _randomize_norm_bias(block)
    block = block.to(dtype)
    x = torch.randn(2, 8, 16, dtype=dtype)

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        apply_plan_actions(block, _plan(r"^proj$"), calibration=lambda: block(x))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_moe_hidden_consumer_is_still_rejected(dtype):
    torch.manual_seed(0)
    block = _MoEBlock().eval()
    _randomize_norm_bias(block)
    block = block.to(dtype)
    x = torch.randn(2, 8, 16, dtype=dtype)

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        apply_plan_actions(block, _plan(r"^gate$"), calibration=lambda: block(x))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_partial_functional_leak_is_still_rejected(dtype):
    """A 30% leak is the smallest old-rejected wrong fold measured (RMS 12.8%)."""

    torch.manual_seed(0)
    block = _LeakBlock(leak=0.3).eval()
    _randomize_norm_bias(block)
    block = block.to(dtype)
    x = torch.randn(2, 8, 16, dtype=dtype)

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        apply_plan_actions(block, _plan(r"^proj$"), calibration=lambda: block(x))


def _cached(model_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - dependency guard
        return False
    return all(
        isinstance(try_to_load_from_cache(model_id, name), str) for name in ("config.json", "model.safetensors")
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real-model bf16 fold needs CUDA")
def test_real_qwen15b_bf16_fold_is_accepted():
    """The issue's 1.5B case: a correct q|gate fold drifts past the old bound."""

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    if not _cached(model_id):
        pytest.skip(f"{model_id} is not in the local Hugging Face cache")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    ).eval()
    text = "The quick brown fox jumps over the lazy dog. " * 400
    input_ids = tokenizer(text, return_tensors="pt").input_ids[:, : 4 * 512].reshape(4, 512).to(model.device)

    with torch.no_grad():
        before = model(input_ids).logits.clone()
    report = apply_plan_actions(
        model,
        _plan(r".*self_attn\.q_proj$|.*mlp\.gate_proj$"),
        calibration=lambda: model(input_ids),
    )
    assert report.applied
    with torch.no_grad():
        after = model(input_ids).logits

    max_diff = protocol_module._output_max_abs_diff(before, after)
    old_limit = 1e-3 + 8.0 * float(torch.finfo(torch.bfloat16).eps) * protocol_module._output_max_abs(before)
    if max_diff <= old_limit:
        pytest.skip("this GPU/kernel does not reproduce the #6349 bf16 drift")
    assert protocol_module._output_argmax_agreement(before, after) >= 0.9
    assert _rms_ratio(before, after) <= 0.05
