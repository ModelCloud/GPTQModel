# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Metric math, metric configs and graded thresholds.

A metric that cannot return exactly zero when both inputs are the same tensor is
measuring something other than their difference. These tests pin that case first,
then the behaviours each metric exists for:

- a constant logit shift keeps every argmax and must still be visible (RMSE),
- more noise must move KLD, TOP_K and RMSE in one direction,
- grades are evaluated in order, so a value can satisfy only one.
"""

import math
from types import SimpleNamespace

import pcre
import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.measure.metrics as metrics_module
from gptqmodel.measure import (
    GradedThresholdConfig,
    KLDConfig,
    MeasureConfig,
    MeasurementReport,
    Metric,
    MetricGrades,
    PPLConfig,
    RMSEConfig,
    TOPKConfig,
    fuse,
    kl_divergence,
    logit_rmse,
    mean_negative_log_likelihood,
    topk_overlap,
)
from gptqmodel.measure.metrics import (
    kl_divergence_sum,
    logit_rmse_sums,
    topk_overlap_sum,
)


def _logits(batch=2, sequence=5, vocab=16, seed=0):
    return torch.randn(batch, sequence, vocab, generator=torch.Generator().manual_seed(seed))


_TOP_K_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _grades(pass_bound="<=0.02", warn_bound="<=0.05"):
    return GradedThresholdConfig(
        grades={MetricGrades.PASS: pass_bound, MetricGrades.WARN: warn_bound,
                MetricGrades.FAIL: "fallthrough"}
    )


_SCORED_INPUT_MESSAGE = (
    "measurement metrics need a non-empty batch and at least 1 scored position, "
    "got batch={batch}, positions={positions}"
)
_NLL_INPUT_MESSAGE = (
    "mean_negative_log_likelihood needs a non-empty batch and at least 2 token "
    "positions (one next-token transition), got batch={batch}, positions={positions}"
)


def _nll_call(logits):
    return mean_negative_log_likelihood(
        logits, torch.zeros(logits.shape[:2], dtype=torch.long)
    )


_METRIC_CALLS = (
    ("mean_negative_log_likelihood", _nll_call),
    ("kl_divergence", lambda logits: kl_divergence(logits, logits)),
    ("kl_divergence_sum", lambda logits: kl_divergence_sum(logits, logits)),
    ("topk_overlap", lambda logits: topk_overlap(logits, logits, k=1)),
    ("topk_overlap_sum", lambda logits: topk_overlap_sum(logits, logits, k=1)),
    ("logit_rmse", lambda logits: logit_rmse(logits, logits)),
    ("logit_rmse_sums", lambda logits: logit_rmse_sums(logits, logits)),
)


def _expected_message(name, batch, positions):
    message = _NLL_INPUT_MESSAGE if name == "mean_negative_log_likelihood" else _SCORED_INPUT_MESSAGE
    return message.format(batch=batch, positions=positions)


@pytest.mark.parametrize("name,call", _METRIC_CALLS, ids=[name for name, _ in _METRIC_CALLS])
@pytest.mark.parametrize(
    "batch,positions",
    [(0, 2), (1, 0)],
    ids=["empty_batch", "empty_sequence"],
)
def test_every_metric_rejects_an_empty_batch_or_sequence(name, call, batch, positions):
    logits = torch.zeros(batch, positions, 4)

    with pytest.raises(ValueError) as raised:
        call(logits)

    assert str(raised.value) == _expected_message(name, batch, positions)


def test_nll_rejects_a_one_token_sequence():
    logits = torch.zeros(1, 1, 4)
    input_ids = torch.zeros(1, 1, dtype=torch.long)

    with pytest.raises(ValueError) as raised:
        mean_negative_log_likelihood(logits, input_ids)

    assert str(raised.value) == _NLL_INPUT_MESSAGE.format(batch=1, positions=1)


@pytest.mark.parametrize(
    "name,call",
    [case for case in _METRIC_CALLS if case[0] != "mean_negative_log_likelihood"],
    ids=[name for name, _ in _METRIC_CALLS if name != "mean_negative_log_likelihood"],
)
def test_distribution_metrics_treat_a_one_token_sequence_as_zero_positions(name, call):
    # A one-token token sequence has no next-token position, so the metric sees
    # an empty position axis and raises the same message as an empty sequence.
    logits = torch.zeros(1, 0, 4)

    with pytest.raises(ValueError) as raised:
        call(logits)

    assert str(raised.value) == _SCORED_INPUT_MESSAGE.format(batch=1, positions=0)


@pytest.mark.parametrize(
    "name,call",
    [case for case in _METRIC_CALLS if case[0] != "mean_negative_log_likelihood"],
    ids=[name for name, _ in _METRIC_CALLS if name != "mean_negative_log_likelihood"],
)
def test_distribution_metrics_accept_one_position(name, call):
    # A two-token sequence has exactly one scored next-token position.
    value = call(torch.zeros(1, 1, 4))

    if isinstance(value, tuple):
        assert all(math.isfinite(float(item)) for item in value)
    else:
        assert math.isfinite(value)


@pytest.mark.parametrize("name,call", _METRIC_CALLS, ids=[name for name, _ in _METRIC_CALLS])
def test_every_metric_accepts_two_positions(name, call):
    value = call(torch.zeros(1, 2, 4))

    if isinstance(value, tuple):
        assert all(math.isfinite(float(item)) for item in value)
    else:
        assert math.isfinite(value)


def test_identity_is_exact():
    logits = _logits()
    assert kl_divergence(logits, logits.clone()) == 0.0
    assert logit_rmse(logits, logits.clone()) == 0.0
    for width in (1, 3, 16):
        assert topk_overlap(logits, logits.clone(), k=width) == 1.0


def test_kl_divergence_ignores_masked_vocabulary_tokens():
    # A suppressed token has zero reference mass; ``-inf - -inf`` used to make
    # the identity case NaN (#7883).
    x = torch.tensor([[[0.0, -float("inf"), 0.0], [0.0, -float("inf"), 0.0]]])

    assert kl_divergence(x, x) == 0.0
    assert kl_divergence_sum(x, x) == (0.0, 2)


def test_kl_divergence_keeps_infinite_divergence_for_missing_candidate_mass():
    reference = torch.tensor([[[0.0, 0.0], [0.0, 0.0]]])
    candidate = torch.tensor([[[0.0, -float("inf")], [0.0, -float("inf")]]])

    assert kl_divergence(reference, candidate) == math.inf


def test_kl_divergence_keeps_infinite_divergence_when_reference_mass_underflows():
    # exp(-110) is ~1.69e-48: strictly positive, but zero in FP32. The
    # reference still assigns mass to the token the candidate assigns zero,
    # so the divergence is infinite rather than zero (#10258).
    reference = torch.tensor([[[0.0, -110.0]]])
    candidate = torch.tensor([[[0.0, -float("inf")]]])

    assert kl_divergence(reference, candidate) == math.inf
    assert kl_divergence_sum(reference, candidate) == (math.inf, 1)


def test_kl_divergence_propagates_invalid_distributions():
    # A NaN logit makes log_softmax NaN; dropping zero/NaN reference mass used
    # to turn that invalid distribution into a finite zero divergence (#10258).
    reference = torch.tensor([[[float("nan"), 0.0]]])
    candidate = torch.tensor([[[0.0, 0.0]]])
    assert math.isnan(kl_divergence(reference, candidate))

    reference = torch.tensor([[[0.0, 0.0]]])
    candidate = torch.tensor([[[float("nan"), 0.0]]])
    assert math.isnan(kl_divergence(reference, candidate))

    # Exact-zero reference mass still contributes zero when both sides mask
    # the same token, even though its log probability is -inf.
    masked = torch.tensor([[[0.0, -float("inf")]]])
    assert kl_divergence(masked, masked) == 0.0


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required"))],
)
def test_kl_divergence_near_identical_sweep_is_non_negative_and_accurate(device):
    reference = torch.zeros(1, 1, 2, device=device)
    for index in range(1, 201):
        candidate = torch.tensor([[[index / 1_000_000, 0.0]]], device=device)
        actual = kl_divergence(reference, candidate)
        expected = math.log1p(2 * math.sinh(index / 4_000_000) ** 2)
        assert actual >= 0.0, f"negative KL {actual} at index={index} on {device}"
        assert actual == pytest.approx(expected, rel=1e-7)


def test_kl_divergence_masked_reference_against_unmasked_candidate():
    reference = torch.tensor([[[0.0, -float("inf")]]])
    candidate = torch.tensor([[[0.0, 0.0]]])

    assert kl_divergence(reference, candidate) == pytest.approx(math.log(2.0), rel=1e-12)


def test_kl_divergence_keeps_infinite_divergence_when_fp64_reference_mass_underflows():
    reference = torch.tensor([[[0.0, -1000.0]]])
    candidate = torch.tensor([[[0.0, -float("inf")]]])

    assert kl_divergence(reference, candidate) == math.inf


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu"), pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA or ROCm required"
    ))],
)
def test_kl_divergence_subnormal_tails_do_not_contribute_negative_terms(device):
    reference = torch.tensor([[[0.0, -738.3933933933933]]], dtype=torch.float64, device=device)
    candidate = torch.tensor([[[0.0, -738.3921933933933]]], dtype=torch.float64, device=device)

    # The true tail term is positive and smaller than half of the least
    # positive FP64 subnormal, so the correctly rounded result is zero.
    assert kl_divergence(reference, candidate) == 0.0


def test_kl_divergence_retains_finite_tail_contribution_after_probability_underflow():
    reference = torch.tensor([[[0.0, -750.0]]], dtype=torch.float64)
    candidate = torch.tensor([[[0.0, -1e100]]], dtype=torch.float64)

    # The reference probability underflows, but the dominant KL term
    # exp(-750) * 1e100 is representable after applying the log ratio.
    expected = math.exp(-750.0 + math.log(1e100))
    assert kl_divergence(reference, candidate) == pytest.approx(expected, rel=1e-12, abs=0)


def test_kl_divergence_preserves_empty_vocabulary_reduction():
    logits = torch.empty(2, 3, 0)

    assert kl_divergence(logits, logits) == 0.0
    assert kl_divergence_sum(logits, logits) == (0.0, 6)


def test_kl_divergence_tiles_strided_inputs_without_full_copy(monkeypatch):
    reference = _logits(batch=2, sequence=6, vocab=16, seed=21)[:, :-1]
    candidate = _logits(batch=2, sequence=6, vocab=16, seed=22)[:, :-1]
    temperature = 1.25
    ref_log = (reference.double() / temperature).log_softmax(dim=-1)
    cand_log = (candidate.double() / temperature).log_softmax(dim=-1)
    expected = (ref_log.exp() * (ref_log - cand_log)).sum().item()

    class RecordAllocations(TorchDispatchMode):
        def __init__(self):
            self.copies = []
            self.normalized_rows = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.clone.default:
                self.copies.append(result.numel())
            elif func == torch.ops.aten._log_softmax.default:
                self.normalized_rows.append(result.numel() // result.shape[-1])
            return result

    # A tile fits three FP64 rows including its vocabulary-sized work buffers.
    monkeypatch.setattr(metrics_module, "_KL_TILE_BYTES", 3 * 16 * 8 * 12)
    recorder = RecordAllocations()
    with recorder:
        total, count = kl_divergence_sum(reference, candidate, temperature=temperature)

    assert count == 10
    assert total == pytest.approx(expected, rel=1e-12)
    assert max(recorder.copies, default=0) <= 3 * 16
    assert recorder.normalized_rows == [3, 3, 2, 2, 3, 3, 2, 2]


def test_kl_divergence_does_not_save_tiles_for_backward(monkeypatch):
    reference = _logits(seed=21).requires_grad_()
    candidate = _logits(seed=22).requires_grad_()
    expected = kl_divergence_sum(reference.detach(), candidate.detach())
    monkeypatch.setattr(metrics_module, "_KL_TILE_BYTES", 1536)

    saved = []

    def record(tensor):
        saved.append(tensor.shape)
        return tensor.detach()

    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        assert kl_divergence_sum(reference, candidate) == pytest.approx(expected)

    assert not saved


def test_kl_divergence_tiles_are_bounded(monkeypatch):
    reference = _logits(batch=2, sequence=5, vocab=16, seed=21)
    candidate = _logits(batch=2, sequence=5, vocab=16, seed=22)
    expected_sum, expected_count = kl_divergence_sum(reference, candidate)

    calls = []
    real_log_softmax = torch.nn.functional.log_softmax

    def spy(input, dim):
        calls.append(tuple(input.shape))
        return real_log_softmax(input, dim=dim)

    monkeypatch.setattr(metrics_module, "_KL_TILE_BYTES", 3 * 16 * 8 * 12)
    monkeypatch.setattr(metrics_module, "F", SimpleNamespace(log_softmax=spy))

    total, count = kl_divergence_sum(reference, candidate)

    assert count == expected_count == 10
    assert total == pytest.approx(expected_sum, rel=1e-6, abs=1e-7)

    def rows(shape):
        return shape[0] if len(shape) == 2 else shape[0] * shape[1]

    # Each distribution must visit all ten positions within the three-row budget.
    assert sum(rows(shape) for shape in calls) == 2 * count
    assert max(rows(shape) for shape in calls) <= 3


def test_kl_divergence_tiles_match_direct_fp64_oracle(monkeypatch):
    reference = _logits(batch=5, sequence=2, vocab=17, seed=21).transpose(0, 1)
    candidate = _logits(batch=5, sequence=2, vocab=17, seed=22).transpose(0, 1)
    assert not reference.is_contiguous()

    reference_fp64 = F.log_softmax(reference.double(), dim=-1)
    candidate_fp64 = F.log_softmax(candidate.double(), dim=-1)
    expected = (reference_fp64.exp() * (reference_fp64 - candidate_fp64)).sum(dim=-1)

    monkeypatch.setattr(metrics_module, "_KL_TILE_BYTES", 3 * 16 * 8 * 12)
    actual = metrics_module._kl_per_position(reference, candidate, temperature=1.0)

    assert actual == pytest.approx(expected, rel=1e-5, abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
@pytest.mark.parametrize("positions,requires_grad", [(1, False), (512, False), (512, True)])
def test_kl_divergence_peak_workspace_is_bounded(positions, requires_grad):
    reference = torch.randn(
        1, positions, 32000, device="cuda", dtype=torch.float16, requires_grad=requires_grad
    )
    candidate = torch.randn_like(reference, requires_grad=requires_grad)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    kl_divergence(reference, candidate)

    torch.cuda.synchronize()
    peak_above_baseline = torch.cuda.max_memory_allocated() - baseline
    assert peak_above_baseline <= 64 * 1024 * 1024


def test_negative_log_likelihood_matches_cross_entropy():
    logits = _logits()
    ids = torch.randint(0, logits.shape[-1], (2, 5), generator=torch.Generator().manual_seed(1))

    total, count = mean_negative_log_likelihood(logits, ids)

    shifted = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
    targets = ids[:, 1:].reshape(-1)
    expected = F.cross_entropy(shifted, targets, reduction="sum")
    assert count == 2 * 4
    assert total == pytest.approx(float(expected), rel=1e-6)


def test_ignore_index_drops_positions():
    logits = _logits()
    ids = torch.randint(0, logits.shape[-1], (2, 5), generator=torch.Generator().manual_seed(2))
    ids[0, 1:] = -100

    total, count = mean_negative_log_likelihood(logits, ids, ignore_index=-100)

    assert count == 4
    assert total > 0


_NLL_DEVICES = (
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
    ),
)


@pytest.mark.parametrize("device", _NLL_DEVICES)
@pytest.mark.parametrize("bad_id", [-1, 2], ids=["negative_sentinel", "out_of_range"])
def test_nll_rejects_out_of_range_unmasked_targets(device, bad_id, monkeypatch):
    # Force one transition per tile and put the bad target in the second tile.
    monkeypatch.setattr(metrics_module, "_NLL_FP32_TILE_BYTES", 16)
    logits = torch.zeros(1, 3, 2, device=device)
    ids = torch.tensor([[0, 1, bad_id]], device=device)

    with pytest.raises(ValueError) as raised:
        mean_negative_log_likelihood(logits, ids)

    assert str(raised.value) == "target token ids must be in [0, 2) for unmasked positions"


@pytest.mark.parametrize("device", _NLL_DEVICES)
def test_nll_uint64_ignores_only_the_exact_id(device):
    logits = torch.zeros(1, 3, 2, device=device)
    max_id = torch.iinfo(torch.uint64).max
    ids = torch.tensor([[0, max_id, 1]], dtype=torch.uint64, device=device)

    with pytest.raises(ValueError) as raised:
        mean_negative_log_likelihood(logits, ids, ignore_index=-1)

    assert "for unmasked positions" in str(raised.value)
    total, count = mean_negative_log_likelihood(logits, ids, ignore_index=max_id)
    assert count == 1
    assert total == pytest.approx(math.log(2.0), rel=1e-6)


def test_nll_rejects_an_empty_vocabulary():
    with pytest.raises(ValueError, match="non-empty vocabulary"):
        mean_negative_log_likelihood(torch.empty(1, 2, 0), torch.zeros(1, 2, dtype=torch.long))


def test_nll_scalar_reads_do_not_grow_with_tile_count(monkeypatch):
    logits = _logits(batch=1, sequence=9, vocab=2)
    ids = torch.zeros((1, 9), dtype=torch.long)
    scalar_reads = []
    for tile_budget in (128, 16):
        monkeypatch.setattr(metrics_module, "_NLL_FP32_TILE_BYTES", tile_budget)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            _, count = mean_negative_log_likelihood(logits, ids)
        assert count == 8
        scalar_reads.append(sum(event.count for event in profile.key_averages() if event.key == "aten::item"))

    assert scalar_reads[0] == scalar_reads[1]


def test_nll_explicit_ignore_index_minus_one_excludes_loss_and_count():
    logits = torch.zeros(1, 3, 2)
    ids = torch.tensor([[0, -1, 1]])

    total, count = mean_negative_log_likelihood(logits, ids, ignore_index=-1)

    assert count == 1
    assert total == pytest.approx(math.log(2.0), rel=1e-6)


def test_nll_allows_masked_negative_targets():
    logits = torch.zeros(1, 3, 2)
    ids = torch.tensor([[0, -1, 1]])

    total_attn, count_attn = mean_negative_log_likelihood(
        logits, ids, attention_mask=torch.tensor([[1, 0, 1]])
    )
    assert (total_attn, count_attn) == (0.0, 0)

    total_score, count_score = mean_negative_log_likelihood(
        logits, ids, score_mask=torch.tensor([[True, False, True]])
    )
    assert count_score == 1
    assert total_score == pytest.approx(math.log(2.0), rel=1e-6)


@pytest.mark.parametrize("device", _NLL_DEVICES)
@pytest.mark.parametrize("dtype", [
    torch.int8, torch.int16, torch.int32, torch.int64,
    torch.uint8, torch.uint16, torch.uint32, torch.uint64,
])
def test_nll_accepts_integral_input_id_dtypes(device, dtype):
    logits = _logits(batch=2, sequence=5, vocab=16, seed=19).to(device)
    ids_long = torch.randint(
        1, 16, (2, 5), generator=torch.Generator().manual_seed(20)
    ).to(device)
    ids_other = ids_long.to(dtype=dtype)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], device=device)

    keep = (mask[:, :-1] & mask[:, 1:]).bool()
    expected = F.cross_entropy(logits[:, :-1][keep], ids_long[:, 1:][keep], reduction="sum")
    total, count = mean_negative_log_likelihood(logits, ids_other, attention_mask=mask)
    assert count == 6
    assert total == pytest.approx(float(expected), rel=1e-6)

    ignore_index = torch.iinfo(dtype).min
    ids_long[0, 2] = ignore_index
    keep[0, 1] = False
    expected = F.cross_entropy(logits[:, :-1][keep], ids_long[:, 1:][keep], reduction="sum")
    total, count = mean_negative_log_likelihood(
        logits, ids_long.to(dtype=dtype), ignore_index=ignore_index, attention_mask=mask
    )
    assert count == 5
    assert total == pytest.approx(float(expected), rel=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.bool])
def test_nll_rejects_non_integer_input_id_dtypes(dtype):
    logits = torch.zeros(1, 3, 2)
    ids = torch.zeros(1, 3, dtype=dtype)

    with pytest.raises(ValueError, match="integer dtype"):
        mean_negative_log_likelihood(logits, ids)


def test_attention_mask_removes_padded_targets():
    logits = _logits(sequence=4, vocab=8, seed=7)
    ids = torch.randint(0, 8, (2, 4), generator=torch.Generator().manual_seed(8))
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])

    masked_total, masked_count = mean_negative_log_likelihood(logits, ids, attention_mask=mask)

    # Same predictions the mask keeps, computed on the trimmed rows. A row of
    # three real tokens makes two predictions (logit i predicts token i + 1),
    # so the padded row contributes two, not three.
    trimmed_total, trimmed_count = mean_negative_log_likelihood(
        logits[1:2, :3, :], ids[1:2, :3]
    )
    row0_total, row0_count = mean_negative_log_likelihood(logits[0:1], ids[0:1])
    assert masked_count == trimmed_count + row0_count == 2 + 3
    assert masked_total == pytest.approx(row0_total + trimmed_total, rel=1e-6)


def test_score_mask_limits_nll_to_its_targets():
    logits = _logits(sequence=5, vocab=8, seed=11)
    ids = torch.randint(0, 8, (2, 5), generator=torch.Generator().manual_seed(12))
    # Score only the last two targets of each row; earlier positions are context.
    score_mask = torch.zeros(2, 5, dtype=torch.bool)
    score_mask[:, 3:] = True

    total, count = mean_negative_log_likelihood(logits, ids, score_mask=score_mask)

    picked = torch.stack([
        F.cross_entropy(logits[row, 2:4].float(), ids[row, 3:5], reduction="sum")
        for row in range(2)
    ]).sum()
    assert count == 4
    assert total == pytest.approx(float(picked), rel=1e-6)


def test_score_mask_and_attention_mask_compose():
    logits = _logits(sequence=4, vocab=8, seed=13)
    ids = torch.randint(0, 8, (2, 4), generator=torch.Generator().manual_seed(14))
    attention = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    score = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=torch.bool)

    _total, count = mean_negative_log_likelihood(
        logits, ids, attention_mask=attention, score_mask=score
    )

    # Row 0 scores positions 2 and 3; row 1 scores positions 1 and 2 (its pad
    # would have been position 3, so the attention mask removes nothing extra).
    assert count == 4


def test_negative_log_likelihood_tiles_match_the_full_reference(monkeypatch):
    vocab = 131072
    logits = _logits(batch=1, sequence=65, vocab=vocab, seed=11)
    ids = torch.randint(0, vocab, (1, 65), generator=torch.Generator().manual_seed(12))
    ids[0, 5] = -100
    attention = torch.ones_like(ids)
    attention[0, 60:] = 0
    score = torch.ones_like(ids, dtype=torch.bool)
    score[0, 50:] = False

    keep = torch.ones((1, 64), dtype=torch.bool)
    keep &= ids[:, 1:] != -100
    keep &= attention[:, 1:].bool()
    keep &= score[:, 1:].bool()
    shifted = logits[:, :-1, :].reshape(-1, vocab).double()
    targets = ids[:, 1:].reshape(-1)
    per_token = F.cross_entropy(
        shifted, targets.masked_fill(~keep.reshape(-1), 0), reduction="none"
    )
    expected_total = float(per_token[keep.reshape(-1)].sum())

    calls = []
    real_cross_entropy = torch.nn.functional.cross_entropy

    def spy(input, target, *args, **kwargs):
        calls.append(tuple(input.shape))
        return real_cross_entropy(input, target, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", spy)

    total, count = mean_negative_log_likelihood(
        logits,
        ids,
        ignore_index=-100,
        attention_mask=attention,
        score_mask=score,
    )

    assert count == int(keep.sum()) == 48
    assert total == pytest.approx(expected_total, rel=1e-6)
    # 64 next-token rows against the 32-row budget for this vocabulary.
    assert [shape[0] for shape in calls] == [32, 32]


def test_negative_log_likelihood_tile_budget_bounds_the_fp32_pair():
    # 32 MiB shared by the FP32 cast and log-softmax of a 131,072-token
    # vocabulary leaves 32 rows per tile.
    assert metrics_module._nll_tile_rows(131072) == 32
    assert metrics_module._nll_tile_rows(8) > 1


def test_negative_log_likelihood_all_masked_tiles_return_zero():
    # 513 next-token rows over a 512-row budget: two tiles, both fully padded.
    logits = _logits(batch=1, sequence=514, vocab=8192, seed=13)
    ids = torch.randint(0, 8192, (1, 514), generator=torch.Generator().manual_seed(14))

    total, count = mean_negative_log_likelihood(
        logits, ids, attention_mask=torch.zeros_like(ids)
    )

    assert (total, count) == (0.0, 0)


def test_more_noise_moves_every_metric_the_same_way():
    reference = _logits(seed=3)
    small = reference + 0.05 * _logits(seed=4)
    large = reference + 0.5 * _logits(seed=5)

    assert kl_divergence(reference, small) < kl_divergence(reference, large)
    assert topk_overlap(reference, small, k=1) > topk_overlap(reference, large, k=1)
    assert logit_rmse(reference, small) < logit_rmse(reference, large)


def test_pooled_sums_match_the_concatenated_sample():
    reference = _logits(seed=15)
    candidate = reference + 0.3 * _logits(seed=16)
    chunks = [slice(0, 1), slice(1, 2)]

    for k in (1, 3):
        total = sum(topk_overlap_sum(reference[c], candidate[c], k=k)[0] for c in chunks)
        count = sum(topk_overlap_sum(reference[c], candidate[c], k=k)[1] for c in chunks)
        assert total / count == pytest.approx(topk_overlap(reference, candidate, k=k))

    total = 0.0
    count = 0
    for chunk in chunks:
        chunk_total, chunk_count = kl_divergence_sum(reference[chunk], candidate[chunk])
        total += chunk_total
        count += chunk_count
    assert total / count == pytest.approx(kl_divergence(reference, candidate))

    for normalize in (False, True):
        error = 0.0
        squared_reference = 0.0
        elements = 0
        for chunk in chunks:
            chunk_error, chunk_reference, chunk_elements = logit_rmse_sums(
                reference[chunk], candidate[chunk], normalize=normalize
            )
            error += chunk_error
            squared_reference += chunk_reference
            elements += chunk_elements
        difference = math.sqrt(error / elements)
        expected = difference
        if normalize:
            expected = difference / math.sqrt(squared_reference / elements)
        assert expected == pytest.approx(logit_rmse(reference, candidate, normalize=normalize))


def test_pooled_rmse_sums_leave_the_inputs_untouched():
    reference = _logits(seed=17)
    candidate = reference + 0.1 * _logits(seed=18)
    before = reference.clone()

    logit_rmse_sums(reference, candidate, normalize=True)

    assert torch.equal(reference, before)


@pytest.mark.parametrize("value", [1.0, 1e20, 1e-24], ids=["unit", "large", "tiny"])
def test_logit_rmse_preserves_extreme_finite_fp32_errors(value):
    reference = torch.tensor([[[0.0, value]]], dtype=torch.float32)
    candidate = torch.zeros_like(reference)
    expected = abs(float(reference[0, 0, 1])) / math.sqrt(2)

    assert logit_rmse(reference, candidate) == pytest.approx(expected, rel=1e-6)
    assert logit_rmse(reference, candidate, normalize=True) == pytest.approx(1.0)

    squared_error, squared_reference, count = logit_rmse_sums(
        reference, candidate, normalize=True
    )
    assert count == 2
    assert math.isfinite(squared_error)
    assert math.isfinite(squared_reference)
    assert squared_error > 0
    assert squared_error == pytest.approx(squared_reference, rel=1e-6)


def test_logit_rmse_sums_chunking_matches_the_fp64_oracle(monkeypatch):
    monkeypatch.setattr(metrics_module, "_RMSE_FP64_CHUNK_ELEMENTS", 4)
    reference = _logits(batch=2, sequence=5, vocab=7, seed=21).transpose(0, 1)
    candidate = _logits(batch=5, sequence=2, vocab=7, seed=22)
    assert not reference.is_contiguous()

    reference_fp64 = reference.to(torch.float64)
    candidate_fp64 = candidate.to(torch.float64)
    expected_error = float(((reference_fp64 - candidate_fp64) ** 2).sum())
    expected_reference = float((reference_fp64 ** 2).sum())

    squared_error, squared_reference, count = logit_rmse_sums(
        reference, candidate, normalize=True
    )

    assert count == reference.numel()
    assert squared_error == pytest.approx(expected_error, rel=1e-12)
    assert squared_reference == pytest.approx(expected_reference, rel=1e-12)


def test_a_constant_shift_is_invisible_to_topk_but_not_to_rmse():
    reference = _logits(seed=6)
    shifted = reference + 5.0

    assert topk_overlap(reference, shifted, k=1) == 1.0
    assert logit_rmse(reference, shifted) == pytest.approx(5.0, rel=1e-6)
    # A constant shift cancels inside softmax: that is why RMSE exists.
    assert abs(kl_divergence(reference, shifted)) < 1e-6


def test_topk_overlap_counts_partial_matches():
    reference = torch.tensor([[[5.0, 4.0, 3.0, 2.0, 1.0], [5.0, 4.0, 3.0, 2.0, 1.0]]])
    candidate = torch.tensor([[[4.0, 5.0, 3.0, 1.0, 2.0], [4.0, 5.0, 3.0, 1.0, 2.0]]])

    assert topk_overlap(reference, candidate, k=1) == 0.0
    assert topk_overlap(reference, candidate, k=3) == 1.0
    assert topk_overlap(reference, candidate, k=4) == pytest.approx(0.75)


@pytest.mark.parametrize("device", _TOP_K_DEVICES)
@pytest.mark.parametrize("vocab", [8, 128, 32000])
def test_topk_overlap_k1_matches_argmax_on_ties(device, vocab):
    reference = torch.zeros(1, 1, vocab, device=device)
    candidate = reference.clone()
    candidate[..., 0] = 1.0

    assert reference.argmax(-1).item() == 0
    assert topk_overlap(reference, candidate, k=1) == 1.0
    assert topk_overlap_sum(reference, candidate, k=1) == (1.0, 1)


@pytest.mark.parametrize("device", _TOP_K_DEVICES)
def test_topk_overlap_k_gt_1_breaks_boundary_ties_by_lowest_index(device):
    reference = torch.zeros(1, 1, 8, device=device)
    candidate = reference.clone()
    candidate[..., :2] = 1.0

    # The lowest-index tie rule selects {0, 1} on both sides. Native topk on
    # CPU can instead select {6, 5} for the all-zero row and return 0.0.
    assert topk_overlap(reference, candidate, k=2) == 1.0
    assert topk_overlap_sum(reference, candidate, k=2) == (1.0, 1)


@pytest.mark.parametrize("device", _TOP_K_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64])
def test_topk_overlap_ties_follow_lowest_index_across_dtypes(device, dtype):
    reference = torch.zeros(1, 1, 8, dtype=dtype, device=device)
    candidate = reference.clone()
    candidate[..., :2] = 1.0

    assert topk_overlap(reference, candidate, k=1) == 1.0
    assert topk_overlap(reference, candidate, k=2) == 1.0


def test_metric_guards():
    reference = _logits(vocab=8)
    with pytest.raises(ValueError, match="shapes differ"):
        kl_divergence(reference, reference[:, :3, :])
    with pytest.raises(ValueError, match="shapes differ"):
        logit_rmse(reference, reference[:, :3, :])
    with pytest.raises(ValueError, match="exceeds the vocabulary"):
        topk_overlap(reference, reference, k=9)
    with pytest.raises(ValueError, match="k must be positive"):
        topk_overlap(reference, reference, k=0)
    with pytest.raises(ValueError, match="temperature"):
        kl_divergence(reference, reference, temperature=0.0)
    with pytest.raises(ValueError, match="at least 2 token positions"):
        mean_negative_log_likelihood(reference[:, :1, :], torch.zeros(2, 1, dtype=torch.long))
    with pytest.raises(ValueError, match="must be \\[batch, sequence, vocab\\]"):
        kl_divergence(reference[0], reference[0])
    with pytest.raises(ValueError, match="reference logit RMS of zero"):
        logit_rmse(torch.zeros_like(reference), torch.zeros_like(reference), normalize=True)


def test_measure_config_takes_one_metric_or_many():
    single = MeasureConfig(metrics=KLDConfig(positions=8))
    assert [type(item).__name__ for item in single.metrics] == ["KLDConfig"]

    many = MeasureConfig(metrics=(Metric.PPL, TOPKConfig(k=(1, 5)), "KLD"))
    assert [type(item).__name__ for item in many.metrics] == [
        "PPLConfig",
        "TOPKConfig",
        "KLDConfig",
    ]
    assert many.config_for(Metric.TOP_K).k == (1, 5)
    assert many.config_for(Metric.RMSE) is None


def test_measure_config_rejects_ambiguous_runs():
    with pytest.raises(ValueError, match="names PPL twice"):
        MeasureConfig(metrics=(Metric.PPL, Metric.PPL))
    with pytest.raises(ValueError, match="unknown metric"):
        MeasureConfig(metrics=("PPL2",))
    with pytest.raises(ValueError, match="at least one metric"):
        MeasureConfig(metrics=())
    with pytest.raises(ValueError, match="max_batches"):
        MeasureConfig(max_batches=0)
    with pytest.raises(ValueError, match="batch"):
        MeasureConfig(batch=0)
    with pytest.raises(ValueError, match="window"):
        PPLConfig(window=1)
    with pytest.raises(ValueError, match="stride"):
        PPLConfig(stride=-1)
    with pytest.raises(ValueError, match="positions"):
        KLDConfig(positions=0)
    with pytest.raises(ValueError, match="positive"):
        TOPKConfig(k=(1, 0))
    with pytest.raises(ValueError, match="at least one width"):
        TOPKConfig(k=())


def test_grades_are_ordered_and_first_match_wins():
    threshold = _grades()
    assert threshold.grade_for(0.01) is MetricGrades.PASS
    assert threshold.grade_for(0.02) is MetricGrades.PASS      # inclusive
    assert threshold.grade_for(0.03) is MetricGrades.WARN
    assert threshold.grade_for(0.05) is MetricGrades.WARN
    assert threshold.grade_for(0.06) is MetricGrades.FAIL      # fallthrough


def test_grade_config_supports_floor_expressions():
    floor = GradedThresholdConfig(
        grades={MetricGrades.PASS: ">=0.99", MetricGrades.WARN: ">=0.95"}
    )
    assert floor.grade_for(0.995) is MetricGrades.PASS
    assert floor.grade_for(0.96) is MetricGrades.WARN
    assert floor.grade_for(0.5) is MetricGrades.FAIL


def test_grade_config_rejects_nonsense():
    with pytest.raises(ValueError, match="unknown grade"):
        GradedThresholdConfig(grades={"GREAT": "<=0.1"})
    with pytest.raises(ValueError, match="fallthrough"):
        GradedThresholdConfig(grades={MetricGrades.FAIL: "<=0.1"})
    with pytest.raises(ValueError, match="must start with one of"):
        GradedThresholdConfig(grades={MetricGrades.PASS: "0.02"})
    with pytest.raises(ValueError, match="is not a number"):
        GradedThresholdConfig(grades={MetricGrades.PASS: "<=abc"})
    with pytest.raises(ValueError, match="at least a PASS or WARN"):
        GradedThresholdConfig(grades={MetricGrades.FAIL: "fallthrough"})


def test_thresholds_live_on_the_metric_configs():
    config = MeasureConfig(
        metrics=(KLDConfig(threshold=_grades()), PPLConfig()),
    )
    thresholds = config.thresholds()
    assert list(thresholds) == ["KLD"]
    assert thresholds["KLD"].grade_for(0.01) is MetricGrades.PASS


def test_metrics_sharing_a_pass_are_fused():
    groups = fuse([PPLConfig(), KLDConfig(), TOPKConfig(k=(1, 5)), RMSEConfig()])
    assert len(groups) == 1
    kinds, members = groups[0]
    assert kinds == ("forward",)
    assert len(members) == 4


def test_a_metric_with_its_own_capture_gets_its_own_pass():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _WeightMetric:
        capture_needs: frozenset = frozenset({"weights"})

    groups = fuse([PPLConfig(), _WeightMetric()])
    assert len(groups) == 2


def test_report_grades_and_verdicts():
    pass_report = MeasurementReport(
        values={"KLD": 0.01}, grades={"KLD": MetricGrades.PASS},
    )
    assert pass_report.overall is MetricGrades.PASS
    assert pass_report.passed is True
    assert "PASS" in pass_report.markdown()

    warn_report = MeasurementReport(values={"KLD": 0.03}, grades={"KLD": MetricGrades.WARN})
    assert warn_report.passed is False
    assert warn_report.warnings == {"KLD": 0.03}
    assert warn_report.violations == {}

    fail_report = MeasurementReport(values={"KLD": 0.2}, grades={"KLD": MetricGrades.FAIL})
    assert fail_report.passed is False
    assert fail_report.violations == {"KLD": 0.2}
    assert fail_report.to_json()["overall"] == "FAIL"


def test_report_without_grades_is_not_a_pass():
    report = MeasurementReport(values={"PPL": 4.1})
    assert report.overall is None
    assert report.passed is None
    assert "no thresholds configured" in report.markdown()
    assert "no thresholds configured" in str(report)
    assert "|" not in str(report)


def test_str_renders_aligned_logbar_columns():
    report = MeasurementReport(
        values={"PPL": 22.85, "KLD": 0.1183, "RMSE": 0.6487, "TOP_K": {1: 0.8242, 5: 0.8352}},
        grades={"KLD": MetricGrades.WARN, "TOP_K": MetricGrades.FAIL},
        reference={"PPL": 22.22},
        batches=4,
        positions=64,
    )

    rendered = str(report)
    assert rendered == report.render()
    assert "|" not in rendered
    assert "measured on 4 batch(es), 64 position(s)" in rendered
    assert rendered.splitlines()[-1] == "result: fail"

    table = rendered.split("\n\n")[0].splitlines()
    assert table[0].split() == ["metric", "value", "reference", "grade"]
    # Every cell starts at the same offset on every line, header through last row.
    starts = [[match.start() for match in pcre.finditer(r"\S+", line)] for line in table]
    assert all(row == starts[0] for row in starts)
    assert [pcre.split(r" {2,}", line.strip()) for line in table[2:]] == [
        ["PPL", "22.85", "22.22", "-"],
        ["KLD", "0.1183", "-", "WARN"],
        ["RMSE", "0.6487", "-", "-"],
        ["TOP_K@1", "0.8242", "-", "FAIL"],
        ["TOP_K@5", "0.8352", "-", "FAIL"],
    ]


def test_markdown_stays_a_github_table():
    report = MeasurementReport(
        values={"PPL": 22.85, "TOP_K": {1: 0.8242}},
        grades={"TOP_K": MetricGrades.FAIL},
        reference={"PPL": 22.22},
    )

    markdown = report.markdown().splitlines()
    assert markdown[0] == "| metric | value | reference | grade |"
    assert markdown[1] == "| --- | --- | --- | --- |"
    assert markdown[2] == "| PPL | 22.85 | 22.22 | - |"
    assert markdown[3] == "| TOP_K@1 | 0.8242 | - | FAIL |"
    assert markdown[-1] == "result: fail"


def test_left_padding_does_not_score_the_padding_to_token_step():
    """Only a real-token -> real-token transition is a scored target (#7816)."""

    logits = torch.zeros(1, 3, 3)
    ids = torch.tensor([[0, 1, 2]])
    mask = torch.tensor([[0, 1, 1]])
    total, count = mean_negative_log_likelihood(logits, ids, attention_mask=mask)
    sliced_total, sliced_count = mean_negative_log_likelihood(logits[:, 1:], ids[:, 1:])
    assert (total, count) == (sliced_total, sliced_count)
    assert count == 1


def test_topk_overlap_workspace_is_bounded_by_the_vocabulary():
    """Overlap must not allocate a positions x k x k comparison tensor (#7815)."""

    logits = torch.rand(1, 8, 512)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        assert topk_overlap(logits, logits, k=256) == 1.0
    allocated = sum(
        entry.cpu_memory_usage
        for entry in profile.key_averages()
        if entry.key in ("aten::eq", "aten::scatter_", "aten::gather")
    )
    # Deterministic top-k keeps a row x k int64 index workspace. A
    # positions x k x k comparison would be 512 KiB bool (2 MiB float).
    assert allocated < 8 * 512 * 16


@pytest.mark.parametrize("tied", [False, True], ids=["random", "tied_maxima"])
def test_topk_overlap_k1_does_not_allocate_vocabulary_scratch(tied):
    vocab = 4096
    logits = torch.rand(1, 8, vocab)
    if tied:
        logits[..., (0, vocab - 1)] = 1.0
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        assert topk_overlap(logits, logits, k=1) == 1.0
    # Even a one-row vocabulary mask would require `vocab` bytes.
    assert max(event.cpu_memory_usage for event in profile.events()) < vocab


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_topk_overlap_boundary_tie_scratch_is_tiled(dtype):
    reference = torch.zeros(35, 2, 32768, dtype=dtype).transpose(0, 1)
    candidate = torch.zeros_like(reference)
    candidate[..., :2] = 1
    candidate[1, -1, 1] = 0
    candidate[1, -1, 2] = 1

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        total, count = topk_overlap_sum(reference, candidate, k=2)

    assert (total, count) == (69.5, 70)
    # Reselecting tied rows or sorting FP64 rows uses int64 scratch, bounded to
    # a tile even when every row ties at the selection boundary.
    assert max(event.cpu_memory_usage for event in profile.events()) < reference.numel() * 8
