# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""AWQ scale search may skip the symmetric overflow guards only when safe.

``_compute_best_scale`` evaluates every candidate scale on the checkpoint grid
that the packer writes. The symmetric staging path repairs a scale whose top
code overflows the checkpoint decode dtype and then clamps the resulting codes.
Those two passes are pure overhead for a group whose largest scaled weight
stays well inside that dtype, so the search classifies each linear once and
passes ``skip_symmetric_bounds=True`` only when the guard cannot fire.

This pins both halves of that contract:

* on a safe group, skipping the guards is bit-identical to running them;
* on a group whose top code would overflow, skipping changes the staged value,
  so the classifier must keep the guard. The scale search must still return the
  same scales as a reference that always runs the guards.

Benchmark note: on SmolLM2-360M (4 calibration rows, CUDA, 4-bit group-128 AWQ)
the guards ran for every one of the 20 candidates in every scaling group.
Skipping them for the provably safe groups cut ``_compute_best_scale`` from
~1.93 s to ~0.83 s and total ``quantize`` from a 15.36 s median to 13.94 s
(ABBA, 4 runs per side) with identical packed tensors and logits.
"""

import types

import pytest
import torch
from torch import nn

from gptqmodel import CalibrationConfig
from gptqmodel.looper.awq_processor import (
    AWQProcessor,
    _awq_symmetric_bound_flags,
    _awq_symmetric_code_bound,
)
from gptqmodel.quantization.config import FORMAT, AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.awq_search import wide_float64


pytestmark = [pytest.mark.cpu]

BITS = 4
GROUP_SIZE = 32
OUT_FEATURES = 16
IN_FEATURES = 64


class _Stub:
    """Call the staging path with only the configuration it reads."""

    def __init__(self, fmt=FORMAT.GEMM, bits=BITS, group_size=GROUP_SIZE):
        self.qcfg = AWQConfig(
            bits=bits, group_size=group_size, sym=True, format=fmt
        )

    _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into


def _stage(stub, weight, *, skip):
    dst = torch.empty_like(weight)
    stub._pseudo_quantize_tensor_into(
        weight,
        dst,
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=True,
        format=FORMAT.GEMM,
        skip_symmetric_bounds=skip,
    )
    return dst


def _reference_code_bound(scales, max_code, decode_dtype):
    """The pre-optimization quotient, with its float64 limit tensor."""

    stored = scales.to(decode_dtype)
    wide_stored = wide_float64(stored)
    limit = torch.tensor(
        float(torch.finfo(decode_dtype).max),
        dtype=torch.float64,
        device=wide_stored.device,
    )
    bound = torch.floor(limit / wide_stored).clamp(max=max_code)
    bound = torch.where(
        torch.isfinite(bound.to(decode_dtype) * wide_stored.to(decode_dtype)),
        bound,
        bound - 1,
    )
    return bound.clamp_(min=0).to(device=scales.device, dtype=scales.dtype)


@pytest.mark.parametrize(
    "dtype,value",
    [
        (torch.float16, 65504.0),
        (torch.float16, 60000.0),
        (torch.float16, -60000.0),
        (torch.float32, 1e30),
        (torch.float32, 1e-8),
    ],
)
def test_code_bound_matches_float64_reference(dtype, value):
    """Replacing the limit tensor with a Python float must not move the bound."""

    scales = torch.tensor([[value / 7.0, value / 3.0, 1e-5]], dtype=dtype)
    got = _awq_symmetric_code_bound(scales, 7, dtype)
    expected = _reference_code_bound(scales, 7, dtype)
    assert torch.equal(got, expected)


def test_safe_predicate_accepts_ordinary_and_rejects_overflowing_weights():
    """The classifier must be conservative exactly at the decode boundary."""

    candidates = torch.stack(
        [
            torch.full((IN_FEATURES,), 0.01),
            torch.full((IN_FEATURES,), 100.0),
        ]
    )
    ordinary = torch.randn(OUT_FEATURES, IN_FEATURES, dtype=torch.float16) * 0.02

    # 65504 / 7 rounds to 9360 in FP16 and 7 * 9360 overflows to inf.
    overflow = torch.full(
        (OUT_FEATURES, IN_FEATURES), 65504.0, dtype=torch.float16
    )
    non_finite = ordinary.clone()
    non_finite[0, 0] = float("inf")
    empty = ordinary.new_empty((0, IN_FEATURES))
    entries = [(weight, torch.float16) for weight in (ordinary, overflow, non_finite, empty)]
    assert _awq_symmetric_bound_flags(entries, candidates) == [True, False, False, False]
    assert _awq_symmetric_bound_flags(
        [(ordinary, torch.float16)], torch.full_like(candidates, float("nan"))
    ) == [False]


def test_skipping_guards_is_exact_on_a_safe_group():
    """A safe group must stage the same bytes with or without the guards."""

    weight = torch.randn(OUT_FEATURES, IN_FEATURES, dtype=torch.float16) * 0.02
    stub = _Stub()
    guarded = _stage(stub, weight, skip=False)
    fast = _stage(stub, weight, skip=True)
    assert torch.equal(fast, guarded)

    candidates = torch.stack([torch.full((IN_FEATURES,), 1.0)])
    assert _awq_symmetric_bound_flags([(weight, torch.float16)], candidates) == [True]


def test_skipping_guards_changes_an_overflowing_group():
    """Prove the guard is load-bearing: skipping it stores an infinite grid."""

    weight = torch.full(
        (OUT_FEATURES, IN_FEATURES), 65504.0, dtype=torch.float16
    )
    stub = _Stub()
    guarded = _stage(stub, weight, skip=False)
    fast = _stage(stub, weight, skip=True)

    assert torch.isfinite(guarded).all()
    assert not torch.equal(fast, guarded)
    candidates = torch.stack([torch.ones(IN_FEATURES)])
    assert _awq_symmetric_bound_flags([(weight, torch.float16)], candidates) == [False]


def _fixture(seed):
    torch.manual_seed(seed)
    layer = nn.Sequential(
        nn.LayerNorm(IN_FEATURES, dtype=torch.float32),
        nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, dtype=torch.float32),
    ).eval()
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(placement=PlacementConfig(device="cpu"), group_size=GROUP_SIZE, sym=True),
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(model=layer, rotary_embedding=None),
        model=layer,
    )
    processor._quant_batch_size = 1
    return processor, layer


def _run(processor, layer, x, *, force_guard):
    calls = {"skip": 0, "guard": 0}
    original = processor._pseudo_quantize_tensor_into

    def wrapped(*args, **kwargs):
        if force_guard:
            kwargs["skip_symmetric_bounds"] = False
        if kwargs.get("skip_symmetric_bounds"):
            calls["skip"] += 1
        else:
            calls["guard"] += 1
        return original(*args, **kwargs)

    processor._pseudo_quantize_tensor_into = wrapped
    try:
        return processor._search_best_scale(layer, layer[0], [layer[1]], x), calls
    finally:
        del processor._pseudo_quantize_tensor_into


def test_scale_search_matches_an_always_guarded_reference():
    """The fast classification must not move the selected scale or loss."""

    x = torch.randn(8, IN_FEATURES, dtype=torch.float32)
    fast_processor, fast_layer = _fixture(7)
    ref_processor, ref_layer = _fixture(7)
    with torch.no_grad():
        ref_layer[1].weight.copy_(fast_layer[1].weight)

    fast_result, fast_calls = _run(fast_processor, fast_layer, x, force_guard=False)
    ref_result, ref_calls = _run(ref_processor, ref_layer, x, force_guard=True)

    # The optimization is actually exercised: at least one candidate took the
    # guard-free path, and the reference never did.
    assert fast_calls["skip"] > 0
    assert ref_calls["skip"] == 0
    assert ref_calls["guard"] > 0

    fast_scales, fast_loss = fast_result[2:]
    ref_scales, ref_loss = ref_result[2:]
    assert torch.equal(fast_scales, ref_scales)
    assert fast_loss == ref_loss


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires an MPS device")
@pytest.mark.parametrize("dtype,value", [(torch.float16, 60000.0), (torch.float32, 1e30)])
def test_code_bound_runs_on_mps_and_matches_cpu(dtype, value):
    """MPS widens the quotient on the host; the recheck must not mix devices."""

    scales = torch.tensor([[value / 7.0, value / 3.0, 1e-5]], dtype=dtype)
    got = _awq_symmetric_code_bound(scales.to("mps"), 7, dtype)
    assert got.device.type == "mps"
    assert torch.equal(got.cpu(), _awq_symmetric_code_bound(scales, 7, dtype))
