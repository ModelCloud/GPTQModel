# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ quantization and processor staging scratch bounds.

The full quantizer previously held a full FP32 weight plane beside the
pre-scaled Hessian and its two full rotation planes, the D1 balance built an
O(numel) CUDA reduction workspace, the exponent screen materialized a full
FP32 scale plane, and the processor staged a full effective weight, its replay
cast and two FP32 comparison casts.  These tests pin the bounded planes and
verify bitwise/parity behavior against independent references.
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.macaq_processor import MacaqProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.ports.runtime import Conv1D
from gptqmodel.quantization import macaq as macaq_core
from gptqmodel.quantization.macaq import MacaqQuantResult


MIB = 1024 * 1024


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live bytes of tensors produced by Torch ops."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak_mib(fn, *inputs):
    probe = _LiveBytesProbe(inputs)
    with probe:
        result = fn()
    del result
    return probe.peak / MIB


def _cuda_peak_mib(device, fn):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = (torch.cuda.max_memory_allocated(device) - baseline) / MIB
    del result
    torch.cuda.empty_cache()
    return peak


def _bit_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    integer = torch.int16 if actual.element_size() == 2 else torch.int32
    return torch.equal(
        actual.contiguous().view(integer),
        expected.contiguous().view(integer),
    )


def _sha16(tensor):
    payload = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def _make_result(dequant, bh, pre_scale, out_features, in_features):
    return MacaqQuantResult(
        W_packed=torch.zeros((out_features, in_features // 2), dtype=torch.uint8, device=dequant.device),
        W_scales=torch.zeros((out_features, in_features // 32), dtype=torch.uint8, device=dequant.device),
        BH=bh,
        in_features=in_features,
        out_features=out_features,
        pre_scale=pre_scale,
        dequantized_weight=dequant,
    )


class _FakeTask:
    nsamples = 64
    qcfg = SimpleNamespace(ridge=1.0)

    def __init__(self, result):
        self.result = result

    def quantize(self):
        return self.result, 0.01, 0.02

    def free(self):
        pass


def _make_processor(result):
    processor = MacaqProcessor.__new__(MacaqProcessor)
    processor.calculate_w_wq_diff = True
    processor.lock = threading.RLock()
    processor.tasks = {"proj": _FakeTask(result)}
    processor.draw_progress = lambda *args, **kwargs: None
    processor._install_packed_replay = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


def test_balance_pre_scale_chunking_parity_and_peak(device, monkeypatch):
    # Small control: force chunking and compare against the unchunked call.
    generator = torch.Generator(device="cpu").manual_seed(17)
    small = (torch.randn(37, 64, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)
    small_x2 = torch.rand(64, generator=generator).to(device) + 0.1
    default = macaq_core.balance_pre_scale_from_diag(small, small_x2, 128.0, 0.75)
    with monkeypatch.context() as patch:
        patch.setattr(macaq_core, "_MACAQ_STD_CHUNK_COLUMNS", 8, raising=False)
        patch.setattr(macaq_core, "_MACAQ_STD_CHUNK_MIN_ELEMENTS", 1, raising=False)
        chunked = macaq_core.balance_pre_scale_from_diag(small, small_x2, 128.0, 0.75)
    assert torch.equal(default, chunked)

    # Large fixture: chunked FP32 std against an independent FP64 formula and
    # bounded peak (the base full-plane std reserves O(numel) CUDA workspace).
    generator = torch.Generator(device="cpu").manual_seed(19)
    weight = (torch.randn(4096, 4096, generator=generator) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    sum_x2 = torch.rand(4096, generator=generator).to(device) * 10.0 + 1.0
    n_tokens = 2048.0
    actual = macaq_core.balance_pre_scale_from_diag(weight, sum_x2, n_tokens, 0.75)

    w_std = weight.double().std(dim=0, correction=1)
    act_rms = (sum_x2.double() / n_tokens).sqrt()
    expected = (w_std.pow(0.75) / act_rms.pow(0.25)).clamp(1e-4, 1e4).float()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert torch.equal(actual.to(torch.bfloat16), expected.to(torch.bfloat16))

    if device.type == "cuda":
        peak = _cuda_peak_mib(
            device,
            lambda: macaq_core.balance_pre_scale_from_diag(weight, sum_x2, n_tokens, 0.75),
        )
        assert peak < 100.0, f"balance pre-scale CUDA peak {peak:.1f} MiB exceeds 100 MiB"
    else:
        peak = _live_peak_mib(
            lambda: macaq_core.balance_pre_scale_from_diag(weight, sum_x2, n_tokens, 0.75),
            weight,
            sum_x2,
        )
        assert peak < 32.0, f"balance pre-scale CPU peak {peak:.1f} MiB exceeds 32 MiB"


def _rtn_oracle(weight, block_size, *, rounding, tie_high=False):
    """Independent FP64 MXFP4 RTN oracle for a weight without near-ties."""

    out_features, in_features = weight.shape
    groups = in_features // block_size
    grouped = weight.double().view(out_features, groups, block_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(amax == 0, torch.full_like(amax, 1e-12), amax)
    log2_scale = torch.floor(torch.log2(amax)) - 2.0
    log2_scale = log2_scale.clamp(-127.0, 127.0)
    scaled = grouped / torch.pow(2.0, log2_scale)
    thresholds = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    code = torch.zeros_like(scaled, dtype=torch.int32)
    for level, threshold in enumerate(thresholds, start=1):
        if rounding == "rne" and level % 2 == 0:
            above = scaled.abs() >= threshold
        else:
            above = scaled.abs() > threshold if not tie_high else scaled.abs() >= threshold
        code += above.to(torch.int32)
    signed = torch.where(code == 0, 7, torch.where(grouped < 0, 7 - code, 7 + code))
    return signed.view(out_features, in_features), log2_scale.squeeze(-1).float()


def test_mxfp4_rtn_tiling_matches_and_boundaries(device, monkeypatch):
    # Exact threshold ties pin both rounding modes without a random near-tie.
    values = torch.tensor(
        [
            5.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 6.0,
            -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -6.0, 0.0,
        ]
        + [0.0] * 16,
        dtype=torch.float32,
        device=device,
    ).view(1, 32)
    reference, log2_ref, _ = macaq_core.mxfp4_rtn_signed_index(values, 32, rounding="reference")
    rne, log2_rne, _ = macaq_core.mxfp4_rtn_signed_index(values, 32, rounding="rne")
    ref_oracle, ref_log2 = _rtn_oracle(values, 32, rounding="reference")
    rne_oracle, rne_log2 = _rtn_oracle(values, 32, rounding="rne")
    assert torch.equal(reference, ref_oracle)
    assert torch.equal(rne, rne_oracle)
    assert torch.equal(log2_ref, ref_log2)
    assert torch.equal(log2_rne, rne_log2)

    # Forced tiny row tiles must match the default tiling bit for bit.
    generator = torch.Generator(device="cpu").manual_seed(23)
    weight = (torch.randn(128, 128, generator=generator) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    full_index, full_log2, full_scale = macaq_core.mxfp4_rtn_signed_index(weight, 32)
    with monkeypatch.context() as patch:
        patch.setattr(macaq_core, "_MACAQ_TILE_ELEMENTS", 128 * 32, raising=False)
        tiled_index, tiled_log2, tiled_scale = macaq_core.mxfp4_rtn_signed_index(weight, 32)
        compact_index, compact_log2, compact_scale = macaq_core.mxfp4_rtn_signed_index(
            weight, 32, return_scale_element=False
        )
    assert torch.equal(full_index, tiled_index)
    assert torch.equal(full_log2, tiled_log2)
    assert _bit_equal(full_scale, tiled_scale)
    assert compact_scale is None
    assert torch.equal(full_index, compact_index)
    assert torch.equal(full_log2, compact_log2)

    for shape in ((0, 64), (4, 0), (0, 0), (3, 32)):
        empty = torch.empty(shape, dtype=torch.float32, device=device)
        index, log2, scale = macaq_core.mxfp4_rtn_signed_index(empty, 32)
        assert index.shape == shape
        assert log2.shape == (shape[0], shape[1] // 32)
        assert scale is not None and scale.shape == shape


def test_screen_block_exponents_skips_full_scale_plane(device):
    generator = torch.Generator(device="cpu").manual_seed(29)
    weight = (torch.randn(64, 128, generator=generator) * 0.02).to(device=device)
    diagonal = torch.rand(128, generator=generator).to(device) + 0.1
    full_index, full_log2, full_scale = macaq_core.screen_block_exponents(weight, diagonal)
    index, log2, scale = macaq_core.screen_block_exponents(
        weight, diagonal, return_scale_element=False
    )
    assert scale is None
    assert full_scale is not None and full_scale.shape == weight.shape
    assert torch.equal(full_index, index)
    assert _bit_equal(full_log2, log2)


@pytest.mark.parametrize("fast", [True, False])
def test_flip_refine_levels_scale_log2_matches_scale_element(device, fast):
    generator = torch.Generator(device="cpu").manual_seed(31)
    weight = (torch.randn(64, 128, generator=generator) * 0.02).to(device=device)
    activations = torch.randn(128, 128, generator=generator).to(device=device)
    hessian = activations.T @ activations
    hessian.diagonal().add_(hessian.diagonal().mean())
    index, log2, scale = macaq_core.mxfp4_rtn_signed_index(weight, 32)
    from_scale = index.clone()
    macaq_core.flip_refine_levels(
        from_scale, scale, weight, hessian, 6, fast=fast, compile_flip=False
    )
    from_log2 = index.clone()
    macaq_core.flip_refine_levels(
        from_log2, None, weight, hessian, 6, fast=fast, compile_flip=False, scale_log2=log2
    )
    assert torch.equal(from_scale, from_log2)


def test_macaq_quantize_weight_bounded_peak_and_reference(device):
    generator = torch.Generator(device="cpu").manual_seed(32)
    weight = (torch.randn(512, 2048, generator=generator) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    activations = torch.randn(512, 2048, generator=generator).to(device=device)
    hessian = activations.T @ activations + torch.eye(2048, device=device)

    def run():
        return macaq_core.macaq_quantize_weight(
            weight,
            hessian,
            512,
            n_flip_iters=2,
            compile_flip=False,
            return_dequantized=True,
        )

    peak = _live_peak_mib(run, weight, hessian)
    assert peak < 75.0, f"macaq_quantize_weight peak {peak:.1f} MiB exceeds 75 MiB"
    result = run()
    assert _sha16(result.W_packed) == "d20873e66e3b0244"
    assert _sha16(result.W_scales.view(torch.uint8)) == "09db8567c40d2d9b"
    assert _sha16(result.pre_scale) == "b5baa903e1d84fa1"
    assert _sha16(result.BH) == "c60b6cb0db86a5ed"
    assert _sha16(result.dequantized_weight) == "507f6652d416ed3d"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("transposed", [False, True])
def test_macaq_processor_process_staging_matches_full_expression(
    device, dtype, transposed
):
    generator = torch.Generator(device="cpu").manual_seed(41)
    out_features, in_features = 33, 128
    dequant = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=torch.float32
    )
    bh = macaq_core.make_hadamard(32, device=device, dtype=torch.bfloat16)
    pre_scale = (torch.rand(in_features, generator=generator) + 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    result = _make_result(dequant, bh, pre_scale, out_features, in_features)
    if transposed:
        module = Conv1D(out_features, in_features).to(device=device, dtype=dtype)
        original = (torch.randn(in_features, out_features, generator=generator) * .02).to(
            device=device, dtype=dtype
        )
    else:
        module = torch.nn.Linear(in_features, out_features, bias=False).to(
            device=device, dtype=dtype
        )
        original = (torch.randn(out_features, in_features, generator=generator) * .02).to(
            device=device, dtype=dtype
        )
    with torch.no_grad():
        module.weight.copy_(original)
    named = NamedModule(module, "proj", "model.proj", layer_index=0)
    processor = _make_processor(result)

    processor.process(named)

    effective = macaq_core.restore_weight_frame(dequant, bh, pre_scale)
    expected_replay = effective.to(dtype=dtype, device=device)
    if transposed:
        expected_replay = expected_replay.T.contiguous()
    expected_diff = original.float() - expected_replay.float()

    assert _bit_equal(named.weight.detach(), expected_replay)
    assert _bit_equal(named.state["w_wq_diff"], expected_diff)
    assert torch.equal(named.state["wq"], expected_replay.detach().to(device="cpu", copy=True))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_macaq_processor_staging_partial_row_tile(device, dtype):
    # 4096 columns make the production 1M-element tile 256 rows wide; 333 rows
    # exercise a full tile followed by a 77-row tail.
    generator = torch.Generator(device="cpu").manual_seed(43)
    out_features, in_features = 333, 4096
    dequant = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=torch.float32
    )
    bh = macaq_core.make_hadamard(32, device=device, dtype=torch.bfloat16)
    pre_scale = (torch.rand(in_features, generator=generator) + 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    result = _make_result(dequant, bh, pre_scale, out_features, in_features)
    module = torch.nn.Linear(in_features, out_features, bias=False).to(
        device=device, dtype=dtype
    )
    original = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=dtype
    )
    with torch.no_grad():
        module.weight.copy_(original)
    named = NamedModule(module, "proj", "model.proj", layer_index=0)
    processor = _make_processor(result)
    processor.process(named)

    effective = macaq_core.restore_weight_frame(dequant, bh, pre_scale)
    expected_replay = effective.to(dtype=dtype, device=device)
    expected_diff = original.float() - expected_replay.float()
    if device.type == "cpu":
        assert _bit_equal(named.weight.detach(), expected_replay)
        assert _bit_equal(named.state["w_wq_diff"], expected_diff)
    else:
        # CUDA batched matmul selects a different reduction for the 256/77-row
        # tile batches than for all 333 rows, so a partial tail can differ in
        # the last FP32 bit; the rounded replay stays within one BF16 ulp.
        tolerance = 2e-4 if dtype == torch.bfloat16 else 1e-6
        torch.testing.assert_close(
            named.weight.detach(), expected_replay, rtol=0, atol=tolerance
        )
        torch.testing.assert_close(
            named.state["w_wq_diff"], expected_diff, rtol=0, atol=tolerance
        )


def test_macaq_processor_process_bounds_staging_peak(device):
    generator = torch.Generator(device="cpu").manual_seed(47)
    out_features, in_features = 4096, 4096
    dequant = (torch.randn(out_features, in_features, generator=generator) * .02).to(
        device=device, dtype=torch.float32
    )
    bh = macaq_core.make_hadamard(32, device=device, dtype=torch.bfloat16)
    pre_scale = (torch.rand(in_features, generator=generator) + 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    module = torch.nn.Linear(
        in_features, out_features, bias=False, dtype=torch.bfloat16
    ).to(
        device=device
    )
    with torch.no_grad():
        module.weight.copy_(
            (torch.randn(out_features, in_features, generator=generator) * .02).to(
                device=device, dtype=torch.bfloat16
            )
        )
    named = NamedModule(module, "proj", "model.proj", layer_index=0)
    packed = torch.zeros((out_features, in_features // 2), dtype=torch.uint8, device=device)
    scales = torch.zeros((out_features, in_features // 32), dtype=torch.uint8, device=device)
    original = named.weight.detach()

    def run():
        named.state.clear()
        named.weight.data = original
        fresh = MacaqQuantResult(
            W_packed=packed,
            W_scales=scales,
            BH=bh,
            in_features=in_features,
            out_features=out_features,
            pre_scale=pre_scale,
            dequantized_weight=dequant,
        )
        processor = _make_processor(fresh)
        processor.process(named)
        return named.state["w_wq_diff"]

    probe = _LiveBytesProbe((dequant, bh, pre_scale, original, packed, scales))
    with probe:
        run()
    peak = probe.peak / MIB
    assert peak < 180.0, f"MacaqProcessor.process staging peak {peak:.1f} MiB exceeds 180 MiB"
