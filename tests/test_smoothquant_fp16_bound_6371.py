# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for #6371: the fp16 smoothquant fold-verification bound.

#6356 relaxed the fold-verification bound for bf16 only. A correct fp16 fold
rounds the rescaled tensors too, and on 7B/8B checkpoints its drift exceeds
``8 * eps * max|logits|`` (2.9% on Llama-3.1-8B) while the output and the
predictions are unchanged. fp16 now takes the same noise-shaped path as bf16,
with tighter bounds because fp16 has 8x the mantissa precision: agreement
``>= 0.9``, relative RMS ``<= 1.5%``, max diff ``<= 8%`` of ``max|logits|``.

The negative cases are the important half. A 10% dense functional-residual
leak is rejected in fp16 (4.8% RMS on the synthetic block, 2.75% on
Qwen2.5-1.5B), although bf16's 5% window accepts it. fp32 stays on the strict
bound.
"""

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


def _row_ratios(reference: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    diff = (actual.to(torch.float64) - reference.to(torch.float64)).abs().reshape(-1, reference.shape[-1])
    row_max = diff.amax(dim=-1)
    row_rms = diff.pow(2).mean(dim=-1).sqrt()
    return float(row_max.sum() / row_rms.sum()), float((row_max / row_rms.clamp_min(1e-30)).max())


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


def _fp16_drift(
    reference: torch.Tensor,
    *,
    max_ratio: float,
    rms_ratio: float,
    df: float = 6.0,
    row_sigma: float = 0.35,
    seed: int = 0,
) -> torch.Tensor:
    """Build a dense, heavy-tailed drift shaped like accumulated fp16 rounding.

    The measured Llama-3.1-8B fp16 fold is 2.9% max / 0.37% RMS with row
    peak/RMS 5.2 (worst 10.5), so this uses a Student-t body with per-row
    scale. The argmax is repaired to keep agreement at 1.0, which is also what
    a correct fold shows (0.997-1.000).
    """

    generator = torch.Generator().manual_seed(seed)
    shape = reference.shape
    reference64 = reference.to(torch.float64)
    rows = reference64.reshape(-1, shape[-1])
    channels = rows.shape[-1]
    delta = torch.distributions.StudentT(df).sample(rows.shape).reshape(shape).to(torch.float64)
    scale = torch.exp(row_sigma * torch.randn(rows.shape[0], 1, generator=generator, dtype=torch.float64))
    delta = (delta.reshape(rows.shape) * scale).reshape(shape)
    delta *= rms_ratio * reference64.pow(2).mean().sqrt() / delta.pow(2).mean().sqrt()
    delta *= max_ratio * reference64.abs().max() / delta.abs().max()
    flat = delta.reshape(-1, channels)
    logits = rows + flat
    winners = rows.argmax(dim=-1)
    moved = logits.argmax(dim=-1) != winners
    if bool(moved.any()):
        need = logits[moved].amax(dim=-1) - logits[moved, winners[moved]] + 1e-4 * reference64.abs().max()
        flat[moved, winners[moved]] += need
    return delta.to(reference.dtype)


def _assert_replayed(model: nn.Module, reference: torch.Tensor, *, dtype: torch.dtype) -> None:
    input_ids = torch.zeros(1, 1, dtype=torch.long)
    capture = protocol_module._Capture(call_args=((input_ids,), {}), call_output=reference)
    protocol_module._assert_fold_preserves_output(
        model,
        capture,
        rule=_rule(r".*\.q_proj$"),
        dtype=dtype,
        folds=["layers.0.input_layernorm"],
    )


def test_fp16_rounding_drift_past_the_strict_bound_is_accepted():
    """The measured 8B fp16 drift (2.9% max, 0.37% RMS) must be accepted."""

    torch.manual_seed(0)
    reference = (torch.rand(4, 16, 1024) * 2.0 - 1.0) * 32.0
    delta = _fp16_drift(reference, max_ratio=0.029, rms_ratio=0.0037)
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))  # consume the capture call

    old_limit = 1e-3 + 8.0 * float(torch.finfo(torch.float16).eps) * reference.abs().max().item()
    assert protocol_module._output_max_abs_diff(reference, reference + delta) > old_limit
    assert protocol_module._output_argmax_agreement(reference, reference + delta) == 1.0
    assert _rms_ratio(reference, reference + delta) <= 0.015
    weighted, worst = _row_ratios(reference, reference + delta)
    assert weighted <= 8.0 and worst <= 16.0

    # Fails at origin/main with ProtocolActionError; passes with the fp16 gate.
    _assert_replayed(model, reference, dtype=torch.float16)


def test_fp32_drift_stays_on_the_strict_bound():
    """The fp16 window must not leak into fp32, where folds are exact."""

    torch.manual_seed(0)
    reference = (torch.rand(4, 16, 1024) * 2.0 - 1.0) * 32.0
    delta = _fp16_drift(reference, max_ratio=0.029, rms_ratio=0.0037)
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.float32)


def test_drift_bf16_accepts_is_rejected_for_fp16():
    """fp16 has 8x the mantissa precision, so its RMS window is tighter."""

    torch.manual_seed(2)
    reference = (torch.rand(4, 16, 1024) * 2.0 - 1.0) * 32.0
    # 3% RMS / 7.5% max: inside the bf16 5% window, outside the fp16 1.5% one.
    delta = _fp16_drift(reference, max_ratio=0.075, rms_ratio=0.030, df=1000.0, row_sigma=0.0, seed=4)
    model = _ReplayDelta(reference, delta)
    model(torch.zeros(1, 1, dtype=torch.long))
    assert 0.02 <= _rms_ratio(reference, reference + delta) <= 0.035

    _assert_replayed(model, reference, dtype=torch.bfloat16)
    with pytest.raises(ProtocolActionError, match="the model output changed"):
        _assert_replayed(model, reference, dtype=torch.float16)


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


class _MaskedLeakBlock(nn.Module):
    """A 30% functional leak applied to only 10% of the sequence positions."""

    def __init__(self, hidden: int = 16, leak: float = 0.3, fraction: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.leak = leak
        self.fraction = fraction

    def forward(self, x):
        hidden = self.norm(x)
        mask = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        mask[..., :: max(1, int(round(1.0 / self.fraction)))] = 1.0
        return x + self.leak * mask.unsqueeze(-1) * hidden + self.proj(hidden)


@pytest.mark.parametrize(
    "block_factory, pattern",
    [
        pytest.param(lambda: _ResidualReuseBlock(), r"^proj$", id="functional-residual"),
        pytest.param(lambda: _MoEBlock(), r"^gate$", id="moe-hidden-consumer"),
        pytest.param(lambda: _LeakBlock(leak=0.3), r"^proj$", id="leak-30pct"),
        pytest.param(lambda: _LeakBlock(leak=0.1), r"^proj$", id="leak-10pct-dense"),
        pytest.param(lambda: _MaskedLeakBlock(), r"^proj$", id="leak-30pct-10pct-tokens"),
    ],
)
def test_fp16_wrong_folds_are_rejected(block_factory, pattern):
    """A consumer the resolver cannot see must stay outside the fp16 window."""

    torch.manual_seed(0)
    block = block_factory().eval()
    _randomize_norm_bias(block)
    block = block.to(torch.float16)
    x = torch.randn(2, 8, 16, dtype=torch.float16)

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        apply_plan_actions(block, _plan(pattern), calibration=lambda: block(x))


def test_fp32_10pct_dense_leak_is_rejected():
    """fp32 keeps the strict bound; the fp16 window does not apply."""

    torch.manual_seed(0)
    block = _LeakBlock(leak=0.1).eval()
    _randomize_norm_bias(block)
    block = block.to(torch.float32)
    x = torch.randn(2, 8, 16, dtype=torch.float32)

    with pytest.raises(ProtocolActionError, match="the model output changed"):
        apply_plan_actions(block, _plan(r"^proj$"), calibration=lambda: block(x))


def _cached(model_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - dependency guard
        return False
    config = try_to_load_from_cache(model_id, "config.json")
    single = try_to_load_from_cache(model_id, "model.safetensors")
    index = try_to_load_from_cache(model_id, "model.safetensors.index.json")
    return isinstance(config, str) and (isinstance(single, str) or isinstance(index, str))


def _real_fold(model_id: str, pattern: str) -> tuple[torch.Tensor, torch.Tensor]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from gptqmodel.utils.dataset_loader import load_dataset

    try:
        dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", local_only=False, split="train")
    except Exception as exc:  # pragma: no cover - offline dataset guard
        pytest.skip(f"wikitext-2 is not available offline: {exc}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, local_files_only=True
    ).to("cuda:0").eval()
    text = "".join(t for t in dataset["text"][:8000] if len(t) > 200)
    input_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=4 * 512).input_ids
    input_ids = input_ids.reshape(4, 512).to(model.device)
    with torch.no_grad():
        before = model(input_ids).logits.clone()
    report = apply_plan_actions(model, _plan(pattern), calibration=lambda: model(input_ids))
    assert report.applied
    with torch.no_grad():
        after = model(input_ids).logits
    return before, after


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real-model fp16 fold needs CUDA")
def test_real_qwen15b_fp16_fold_is_accepted():
    """The issue's 1.5B case: a correct q|gate fp16 fold is accepted."""

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    if not _cached(model_id):
        pytest.skip(f"{model_id} is not in the local Hugging Face cache")

    before, after = _real_fold(model_id, r".*self_attn\.q_proj$|.*mlp\.gate_proj$")
    max_diff = protocol_module._output_max_abs_diff(before, after)
    max_abs = protocol_module._output_max_abs(before)
    assert max_diff / max_abs <= 0.08
    assert _rms_ratio(before, after) <= 0.015
    assert protocol_module._output_argmax_agreement(before, after) >= 0.9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real-model fp16 fold needs CUDA")
@pytest.mark.parametrize(
    "model_id",
    ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "unsloth/Llama-3.1-8B-Instruct"],
)
def test_real_7b_8b_fp16_drift_past_the_strict_bound_is_accepted(model_id):
    """The #6371 case: a correct 7B/8B fp16 fold drifts past the strict bound."""

    if not _cached(model_id):
        pytest.skip(f"{model_id} is not in the local Hugging Face cache")

    before, after = _real_fold(model_id, r".*self_attn\.q_proj$")
    max_diff = protocol_module._output_max_abs_diff(before, after)
    old_limit = 1e-3 + 8.0 * float(torch.finfo(torch.float16).eps) * protocol_module._output_max_abs(before)
    if max_diff <= old_limit:
        pytest.skip("this GPU/kernel does not reproduce the #6371 fp16 drift")
    assert protocol_module._output_argmax_agreement(before, after) >= 0.9
    assert _rms_ratio(before, after) <= 0.015
    assert max_diff / protocol_module._output_max_abs(before) <= 0.08
