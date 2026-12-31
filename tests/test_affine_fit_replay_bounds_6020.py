# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Acceptance fixtures for the affine weight-fit replay contract (#6020).

A weight grid is fitted on an FP32 working copy and narrowed back to the
module's replay dtype.  The fit therefore owns the scale, the zero point and
the inclusive code range together; a code range computed in a different
(pre-smoothing) domain can still narrow to ``-inf``.  These tests drive the
real RTN and calibrated GPTQ paths, the real packer, the smoothed GPTQ
fallbacks, the grouped fits and the fused CUDA block update, and compare the
packed bytes of ordinary inputs with the pre-change (unbounded) fit.

The endpoint oracle is the same one used by the two landed fixes:
``-65504`` at ``a = 61408`` (code 0) and ``-57344`` at ``a = 61440`` (code 1)
for a symmetric INT4 group.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.config import (
    Fallback,
    FallbackStrategy,
    QuantizeConfig,
    RTNConfig,
    SmoothRowCol,
)
from gptqmodel.quantization.gptq import GPTQ, _dynamic_group_processing_blocks
from gptqmodel.quantization.quantizer import (
    SCALE_STORAGE_FLOOR,
    FitLimits,
    Quantizer,
)
from gptqmodel.quantization.rtn import RTN


WIDTH = 32
GROUP_SIZE = 32
BITS = 4
MAXQ = (1 << BITS) - 1
FP16_MAX = torch.finfo(torch.float16).max


def _endpoint_weight(magnitude: float, *, width: int = WIDTH) -> torch.Tensor:
    """Rows of ``[-a, a, 0, ...]``; one group per row sets the fitted range."""

    weight = torch.zeros(width, width, dtype=torch.float16)
    weight[:, 0] = -magnitude
    weight[:, 1] = magnitude
    return weight


def _rtn_config() -> RTNConfig:
    return RTNConfig(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=True,
        format=FORMAT.GPTQ,
        desc_act=False,
        mse=None,
        gsq=None,
        offload=OffloadConfig(enabled=False),
    )


def _gptq_config(*, group_size: int = GROUP_SIZE, fallback=None) -> QuantizeConfig:
    return QuantizeConfig(
        bits=BITS,
        group_size=group_size,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        format=FORMAT.GPTQ,
        offload=OffloadConfig(enabled=False),
        fallback=fallback,
    )


def _rtn_quantize(weight: torch.Tensor):
    layer = nn.Linear(WIDTH, WIDTH, bias=False, dtype=weight.dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return RTN(layer, _rtn_config()).quantize()


def _gptq_quantize(
    weight: torch.Tensor,
    *,
    group_size: int = GROUP_SIZE,
    fallback=None,
    blocksize: int = 128,
):
    width = weight.shape[1]
    layer = nn.Linear(width, width, bias=False, dtype=weight.dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
    task = GPTQ(layer, _gptq_config(group_size=group_size, fallback=fallback))
    task.quantizer.configure(perchannel=True)
    task.add_batch(torch.eye(width, dtype=weight.dtype).unsqueeze(0), None)
    return task.quantize(blocksize=blocksize)


def _pack(quantized, scale, zero, g_idx, *, width: int, group_size: int):
    """Run the real GPTQ packer over the solver's replay weight."""

    module = TorchLinear(
        bits=BITS,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=width,
        out_features=width,
        bias=False,
        format=FORMAT.GPTQ,
    )
    linear = nn.Linear(width, width, bias=False, dtype=quantized.dtype)
    with torch.no_grad():
        linear.weight.copy_(quantized)
    module.pack_block(linear, scale.clone(), zero.clone(), g_idx.clone(), workers=1)
    return module


def _unpack_codes(module, scale, zero, g_idx):
    """Independently recover the packed codes from the dequantized weight.

    The packers never see the quantizer's integer codes: they store them in
    ``qweight`` and a reader recovers them with ``round(Q / scale) + zero``.
    Doing that here keeps the assertion independent of the solver's ``Q``.
    """

    decoded = module.dequantize_weight(dtype=torch.float32)
    group_scale = scale.to(torch.float32).T[g_idx.long()]
    group_zero = zero.to(torch.float32).T[g_idx.long()]
    codes = torch.clamp(torch.round(decoded / group_scale) + group_zero, 0, MAXQ)
    return codes.to(torch.int64), decoded


@pytest.mark.parametrize(
    "magnitude,expected_value,expected_code",
    [(61408.0, -FP16_MAX, 0), (61440.0, -57344.0, 1)],
)
def test_rtn_endpoint_replays_and_unpacks_the_selected_code(
    magnitude, expected_value, expected_code
):
    """RTN: the endpoint code is chosen during the fit and survives packing."""

    quantized, scale, zero, g_idx, *_rest = _rtn_quantize(
        _endpoint_weight(magnitude)
    )

    assert quantized.dtype == torch.float16
    assert torch.isfinite(quantized).all()
    assert quantized[0, 0].item() == expected_value
    assert torch.equal(zero, torch.full_like(zero, 8))

    module = _pack(quantized, scale, zero, g_idx, width=WIDTH, group_size=GROUP_SIZE)
    codes, decoded = _unpack_codes(module, scale, zero, g_idx)

    assert codes[0, 0].item() == expected_code
    assert codes[1, 0].item() == MAXQ
    assert codes[2, 0].item() == 8
    assert decoded[0, 0].item() == expected_value
    assert torch.isfinite(decoded).all()


def test_rtn_tiny_nonzero_group_keeps_a_storable_fp16_scale():
    """Issue #7891: finite FP16 groups must pack even when their span is tiny.

    The CPU/Torch fit already applies ``SCALE_STORAGE_FLOOR``; this drives the
    same tiny nonzero group through RTN and the real GPTQ packer so the shared
    contract is covered without Metal.
    """

    width = 512
    group_size = 128
    weight = torch.zeros(width, width, dtype=torch.float16)
    weight[:, 0] = 2.0**-24
    layer = nn.Linear(width, width, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.copy_(weight)

    config = RTNConfig(
        bits=BITS,
        group_size=group_size,
        sym=True,
        format=FORMAT.GPTQ,
        desc_act=False,
        mse=None,
        gsq=None,
        offload=OffloadConfig(enabled=False),
    )
    quantized, scale, zero, g_idx, *_rest = RTN(layer, config).quantize()

    assert torch.isfinite(scale).all()
    assert bool((scale > 0).all())
    assert bool((scale.to(torch.float16) != 0).all())
    assert torch.isfinite(quantized).all()

    module = _pack(
        quantized, scale, zero, g_idx, width=width, group_size=group_size
    )
    assert torch.isfinite(module.dequantize_weight(dtype=torch.float32)).all()


@pytest.mark.parametrize(
    "magnitude,expected_value,expected_code",
    [(61408.0, -FP16_MAX, 0), (61440.0, -57344.0, 1)],
)
def test_calibrated_gptq_endpoint_replays_and_unpacks_the_selected_code(
    magnitude, expected_value, expected_code
):
    """Calibrated GPTQ: the group fit owns the same endpoint bounds."""

    quantized, scale, zero, g_idx, *_rest = _gptq_quantize(
        _endpoint_weight(magnitude)
    )

    assert quantized.dtype == torch.float16
    assert torch.isfinite(quantized).all()
    assert quantized[0, 0].item() == expected_value
    assert torch.equal(zero, torch.full_like(zero, 8))

    module = _pack(quantized, scale, zero, g_idx, width=WIDTH, group_size=GROUP_SIZE)
    codes, decoded = _unpack_codes(module, scale, zero, g_idx)

    assert codes[0, 0].item() == expected_code
    assert codes[1, 0].item() == MAXQ
    assert codes[2, 0].item() == 8
    assert decoded[0, 0].item() == expected_value
    assert torch.isfinite(decoded).all()


def test_grouped_fit_keeps_a_different_code_range_per_group():
    """A grouped fit must not reuse the first group's admissible range."""

    width = 64
    group_size = 32
    weight = torch.zeros(width, width, dtype=torch.float16)
    # Group 0 cannot reach code 0; the adjacent group still can.
    weight[:, 0] = -61440.0
    weight[:, 1] = 61440.0
    weight[:, 32] = -61408.0
    weight[:, 33] = 61408.0

    layer = nn.Linear(width, width, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.copy_(weight)
    task = GPTQ(layer, _gptq_config(group_size=group_size))
    task.quantizer.configure(perchannel=True)

    first = task._fit_weight_params(task.clone_module()[:, :group_size])
    second = task._fit_weight_params(task.clone_module()[:, group_size:])
    assert first.code_lo.flatten()[0].item() == 1
    assert second.code_lo.flatten()[0].item() == 0
    assert first.scale.flatten()[0].item() != second.scale.flatten()[0].item()

    task.add_batch(torch.eye(width, dtype=torch.float16).unsqueeze(0), None)
    quantized, scale, zero, g_idx, *_rest = task.quantize()
    module = _pack(
        quantized, scale, zero, g_idx, width=width, group_size=group_size
    )
    codes, decoded = _unpack_codes(module, scale, zero, g_idx)

    # Input lane 0 is group 0 (code 1); lane 32 is group 1 (code 0).
    assert codes[0, 0].item() == 1
    assert codes[32, 0].item() == 0
    assert decoded[0, 0].abs().item() == 57344.0
    assert decoded[32, 0].abs().item() == FP16_MAX
    assert torch.isfinite(decoded).all()


def _smoothed_fallback_weight(
    *, magnitude: float = 65000.0, ratio: float = 1.001
) -> torch.Tensor:
    """A row whose RMS-normalized endpoint still rounds to code 0.

    ``SmoothRowCol`` divides by the row RMS and restores it afterwards.  All
    but one lane are ``-a`` and the last is ``-a * ratio``, so the normalized
    magnitude is just above one and the un-scaled finite bound admits code 0;
    restored, that code reconstructs outside FP16.
    """

    weight = torch.full((WIDTH, WIDTH), -magnitude, dtype=torch.float16)
    weight[0, 0] = -magnitude * ratio
    return weight


@pytest.mark.parametrize(
    "strategy",
    [
        FallbackStrategy.MIDPOINT,
        FallbackStrategy.MEAN,
        FallbackStrategy.MEDIAN,
        FallbackStrategy.STDCLIP,
    ],
)
@pytest.mark.parametrize("axis", ["row", "col"])
def test_smoothed_gptq_fallback_keeps_the_replay_finite(strategy, axis):
    """The restored smoothing factor belongs to the finite replay bound.

    At HEAD the fallback derived the storage floor in the smoothed domain but
    passed the final-domain ``value_limit`` unchanged, so code 0 reconstructed
    ``-inf`` after the restore.
    """

    fallback = Fallback(
        strategy=strategy,
        threshold=1e9,
        smooth=SmoothRowCol(axis=axis, group_size_threshold=0),
    )
    quantized, scale, zero, g_dir, *_rest = _gptq_quantize(
        _smoothed_fallback_weight(), fallback=fallback
    )

    assert torch.isfinite(quantized).all(), (
        f"{strategy.value}/{axis}: the restored smoothed grid narrowed to "
        f"{int((~torch.isfinite(quantized)).sum())} non-finite elements"
    )
    assert quantized[0, 0].abs().item() <= FP16_MAX
    assert quantized[0, 0].abs().item() >= 60000.0

    module = _pack(quantized, scale, zero, g_dir, width=WIDTH, group_size=GROUP_SIZE)
    codes, decoded = _unpack_codes(module, scale, zero, g_dir)
    assert codes[0, 0].item() == 1
    assert decoded[0, 0].abs().item() <= FP16_MAX


def test_fit_limits_apply_a_non_unit_restore_factor_to_the_codes():
    """A non-unit factor moves both the floor and the admissible range."""

    factor = 4.0
    limits = FitLimits.for_dtype(torch.float16, restore_factor=factor)
    assert limits.max_abs_value == pytest.approx(FP16_MAX / factor)
    assert limits.scale_floor == pytest.approx(SCALE_STORAGE_FLOOR / factor)

    # ``FP16_MAX / factor`` restored by ``factor`` is the FP16 endpoint; its
    # normalized grid still selects code 0 unless the fit is bounded.
    normalized = torch.zeros(1, WIDTH, dtype=torch.float32)
    normalized[0, 0] = -FP16_MAX / factor
    normalized[0, 1] = FP16_MAX / factor

    quantizer = Quantizer(qcfg=_rtn_config())
    quantizer.configure(perchannel=True)
    grid = quantizer.fit_weight(normalized, limits)

    assert grid.bounded
    assert grid.code_lo.flatten()[0].item() == 1
    assert grid.code_hi.flatten()[0].item() == MAXQ
    restored = quantizer.quantize(normalized) * factor
    assert torch.isfinite(restored).all()
    assert restored[0, 0].abs().item() <= FP16_MAX


def _legacy_limits_for_module(
    cls,
    module,
    *,
    storage_floor=SCALE_STORAGE_FLOOR,
    restore_factor=None,
    bound_fp32=False,
):
    """Reconstruct the pre-change limit split for the byte-equality oracle.

    Before #6020 the smoothed call sites divided the storage floor by the
    restoring factor but kept the finite magnitude in the final domain.  The
    two halves drifted; for ordinary in-range groups both produce the natural
    code range, so the packed bytes must stay identical.
    """

    weight = getattr(module, "weight", None)
    dtype = getattr(weight, "dtype", None)
    max_abs = None
    if dtype is not None and dtype.is_floating_point:
        if dtype != torch.float32 or bound_fp32:
            max_abs = float(torch.finfo(dtype).max)
    if restore_factor is not None:
        return FitLimits(
            dtype=dtype,
            max_abs_value=max_abs,
            scale_floor=storage_floor / restore_factor,
        )
    return FitLimits(dtype=dtype, max_abs_value=max_abs, scale_floor=storage_floor)


def _assert_same_packed_bytes(left, right):
    assert torch.equal(left.qweight, right.qweight)
    assert torch.equal(left.qzeros, right.qzeros)
    assert torch.equal(left.scales, right.scales)
    assert torch.equal(left.g_idx, right.g_idx)


def test_ordinary_rtn_packed_bytes_match_the_pre_change_fit(monkeypatch):
    """An in-range group keeps the exact bytes of the unbounded fit."""

    weight = _endpoint_weight(1000.0)
    quantized, scale, zero, g_dir, *_rest = _rtn_quantize(weight)
    packed = _pack(quantized, scale, zero, g_dir, width=WIDTH, group_size=GROUP_SIZE)

    monkeypatch.setattr(
        FitLimits, "for_module", classmethod(_legacy_limits_for_module)
    )
    legacy_q, legacy_s, legacy_z, legacy_g, *_rest = _rtn_quantize(weight)
    legacy = _pack(
        legacy_q, legacy_s, legacy_z, legacy_g, width=WIDTH, group_size=GROUP_SIZE
    )

    _assert_same_packed_bytes(packed, legacy)


def test_ordinary_gptq_packed_bytes_match_the_pre_change_fit(monkeypatch):
    """The calibrated in-range path is byte-identical to the unbounded fit."""

    weight = _endpoint_weight(1000.0)
    quantized, scale, zero, g_dir, *_rest = _gptq_quantize(weight)
    packed = _pack(quantized, scale, zero, g_dir, width=WIDTH, group_size=GROUP_SIZE)

    monkeypatch.setattr(
        FitLimits, "for_module", classmethod(_legacy_limits_for_module)
    )
    legacy_q, legacy_s, legacy_z, legacy_g, *_rest = _gptq_quantize(weight)
    legacy = _pack(
        legacy_q, legacy_s, legacy_z, legacy_g, width=WIDTH, group_size=GROUP_SIZE
    )

    _assert_same_packed_bytes(packed, legacy)


def test_ordinary_smoothed_fallback_packed_bytes_match_the_pre_change_fit(
    monkeypatch,
):
    """The smoothing fix is inert for an in-range group: same packed bytes."""

    fallback = Fallback(
        strategy=FallbackStrategy.MIDPOINT,
        threshold=1e9,
        smooth=SmoothRowCol(axis="row", group_size_threshold=0),
    )
    weight = torch.full((WIDTH, WIDTH), -1000.0, dtype=torch.float16)
    weight[0, 0] = -1001.0

    quantized, scale, zero, ge_dir, *_rest = _gptq_quantize(
        weight, fallback=fallback
    )
    packed = _pack(
        quantized, scale, zero, ge_dir, width=WIDTH, group_size=GROUP_SIZE
    )

    monkeypatch.setattr(
        FitLimits, "for_module", classmethod(_legacy_limits_for_module)
    )
    legacy_q, legacy_s, legacy_z, legacy_g, *_rest = _gptq_quantize(
        weight, fallback=fallback
    )
    legacy = _pack(
        legacy_q, legacy_s, legacy_z, legacy_g, width=WIDTH, group_size=GROUP_SIZE
    )

    _assert_same_packed_bytes(packed, legacy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_fused_block_update_consumes_the_group_bounds(monkeypatch):
    """The fused kernel must receive the selected group's code range.

    Native block update is only selected for a CUDA module, ``blocksize=128``
    and the stock quantizer.  The fused and eager paths are driven on the same
    FP16 endpoint layer and their selected lanes must match.
    """

    from gptqmodel.quantization import gptq_cuda
    from gptqmodel.utils.kernel import (
        KernelConfig,
        configure_kernel,
        reset_kernel_config,
    )

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    device = torch.device("cuda:0")
    width = 256
    weight = torch.zeros(width, width, dtype=torch.float16, device=device)
    weight[:, 0] = -61440.0
    weight[:, 1] = 61440.0

    launches = []
    original = gptq_cuda.gptq_block_update

    def counted(*args, **kwargs):
        launches.append((args[5], args[6]))
        return original(*args, **kwargs)

    monkeypatch.setattr(gptq_cuda, "gptq_block_update", counted)

    def run(fused: bool):
        configure_kernel(KernelConfig(gptq_fused_block_update=fused))
        layer = nn.Linear(width, width, bias=False, dtype=torch.float16, device=device)
        with torch.no_grad():
            layer.weight.copy_(weight)
        task = GPTQ(layer, _gptq_config(group_size=128))
        task.quantizer.configure(perchannel=True)
        task.add_batch(
            torch.eye(width, dtype=torch.float16, device=device).unsqueeze(0), None
        )
        result = task.quantize(blocksize=128)
        torch.cuda.synchronize(device)
        return result

    try:
        fused, *_rest = run(True)
        launches_before_eager = len(launches)
        eager, *_rest = run(False)
    finally:
        reset_kernel_config()

    # Two 128-column blocks must take the fused path; the eager run takes none.
    expected_launches = sum(
        stop - start == 128
        for start, stop in _dynamic_group_processing_blocks(width, 128, 128)
    )
    assert expected_launches == 2
    assert len(launches) - launches_before_eager == 0
    assert launches_before_eager == expected_launches

    # The first processing block contains the endpoint. Its admissible range
    # excludes code 0, and the fused kernel receives that range.
    first_lo, first_hi = launches[0]
    second_lo, second_hi = launches[1]
    assert first_lo is not None and first_hi is not None
    assert second_lo is not None and second_hi is not None
    assert first_lo[0, 0].item() == 1
    assert second_lo[0, 0].item() == 0
    assert first_hi[0, 0].item() == MAXQ

    assert fused.dtype == torch.float16
    assert torch.isfinite(fused).all()
    assert fused[0, 0].item() == -57344.0
    # The same oracle the endpoint fixtures use, on the native path.
    assert torch.equal(fused[:, 0], eager[:, 0])
    assert torch.equal(fused, eager)
