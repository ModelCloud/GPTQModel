# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TWLA decode and forward scratch bounds.

The packed ternary layout decodes sixteen two-bit lanes per INT32 word.
Expanding those lanes through INT64 intermediates or materialising a full
FP32 weight per group made a 4096-wide layer allocate hundreds of MiB of
transient scratch, even for a single decoded row.  These tests pin the
bounded working set while comparing every path with an independent oracle
built from the original ternary codes and metadata.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear import twla as twla_module
from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
from gptqmodel.quantization.twla import (
    TRITS_PER_WORD,
    e2m_atq,
    pack_trits,
    quantize_activation,
    twla_block_quantize,
    unpack_trits,
)
from gptqmodel.utils.arch import tuning_family


MIB = 1024 * 1024


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


class _LiveBytesProbe(TorchDispatchMode):
    """Track the peak live bytes of tensors produced by Torch ops.

    Weak references avoid extending any tensor lifetime, so a temporary that
    is released before the next operation stops counting immediately. Storages
    owned by caller inputs are excluded so a sliced view is not mistaken for a
    fresh allocation.
    """

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self.max_single = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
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
            size = storage.nbytes()
            self._refs[ptr] = (weakref.ref(storage), size)
            self.max_single = max(self.max_single, size)

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _peak_mib(fn, *inputs):
    probe = _LiveBytesProbe(inputs)
    with probe:
        result = fn()
    return probe.peak / MIB, result


def _require_fused_family():
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime is unavailable")
    family = tuning_family(torch.device("cuda"))
    if family not in twla_module.TWLA_FUSED_FAMILIES:
        pytest.skip(f"the fused TWLA GEMM is not enabled on the {family!r} family")
    if twla_module._twla_gpu_gemm() is None:
        pytest.skip("the fused TWLA GEMM requires Triton")


def _build_kernel(
    device: torch.device,
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    kotms: bool = False,
    act_bits: int = 16,
    seed: int = 20261228,
):
    """Build a kernel from known codes and return independent oracle inputs."""

    generator = torch.Generator().manual_seed(seed)
    groups = 1 if group_size == -1 else (in_features + group_size - 1) // group_size
    trits = torch.randint(
        -1, 2, (out_features, in_features), dtype=torch.int8, generator=generator
    )
    scales = (torch.randn(groups, out_features, generator=generator) * 0.05).to(
        torch.float16
    )
    shifts = (torch.randn(groups, out_features, generator=generator) * 0.01).to(
        torch.float16
    )
    if group_size == -1:
        g_idx = torch.zeros(in_features, dtype=torch.int32)
    else:
        g_idx = torch.arange(in_features, dtype=torch.int32) // group_size

    kernel = TwlaTorchLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        sym=False,
        desc_act=False,
        dtype=torch.float16,
        bias_dtype=torch.float16,
        register_buffers=False,
    ).to(device)
    kernel._allocate_buffers(bias=False, device=device)
    with torch.no_grad():
        kernel.qweight.copy_(pack_trits(trits).to(device))
        kernel.scales.copy_(scales.to(device))
        kernel.shifts.copy_(shifts.to(device))
        kernel.g_idx.copy_(g_idx.to(device))
        if kotms:
            kernel.twla_l.copy_(torch.eye(kernel.dim_l, device=device))
            kernel.twla_r.copy_(torch.eye(kernel.dim_r, device=device))
            kernel.twla_enabled.fill_(1)
        else:
            kernel.twla_enabled.zero_()
        kernel.act_bits.fill_(act_bits)
        kernel.act_clip.fill_(1.0)
    kernel.post_init()
    return kernel.eval(), trits, scales, shifts, g_idx


def _oracle_weight(trits, scales, shifts, g_idx):
    groups = g_idx.long()
    return (
        trits.float() * scales.float()[groups].t() + shifts.float()[groups].t()
    )


def _reference_quantize(x, bits, group_size):
    """Independent non-in-place activation quantizer for the oracle."""

    levels = float((1 << bits) - 1)
    wide = x.float()
    limit = min(
        torch.finfo(x.dtype).max if x.is_floating_point() else torch.finfo(torch.float32).max,
        torch.finfo(torch.float32).max,
    )
    wide = wide.clamp(min=-limit, max=limit)
    rows, cols = wide.shape
    group = cols if group_size is None or group_size <= 0 else min(group_size, cols)
    groups = (cols + group - 1) // group
    pad = groups * group - cols
    work = torch.nn.functional.pad(wide, (0, pad)) if pad else wide
    grouped = work.reshape(rows, groups, group)
    if pad:
        prefix = (groups - 1) * group
        full = wide[:, :prefix].reshape(rows, groups - 1, group)
        tail = wide[:, prefix:]
        minimum = torch.cat((full.amin(-1), tail.amin(1, keepdim=True)), dim=1)
        maximum = torch.cat((full.amax(-1), tail.amax(1, keepdim=True)), dim=1)
    else:
        minimum = grouped.amin(-1)
        maximum = grouped.amax(-1)
    step = (maximum.double() - minimum.double()) / levels
    scale = step.clamp_min(1e-8).to(wide.dtype)
    zero = torch.round(-minimum / scale).unsqueeze(-1)
    codes = torch.round(grouped / scale.unsqueeze(-1) + zero).clamp_(0.0, levels)
    dequant = ((codes - zero) * scale.unsqueeze(-1)).reshape(rows, -1)
    if pad:
        dequant = dequant[:, :cols]
    return dequant.reshape(x.shape).to(x.dtype)


def _reference_pack_trits(trits):
    """Independent lane-by-lane packing oracle for a small row count."""

    rows, cols = trits.shape
    words = cols // TRITS_PER_WORD
    packed = torch.zeros((words, rows), dtype=torch.int32)
    for row in range(rows):
        for word in range(words):
            value = 0
            for lane in range(TRITS_PER_WORD):
                code = int(trits[row, word * TRITS_PER_WORD + lane]) + 1
                value += code << (2 * lane)
            value &= 0xFFFFFFFF
            if value >= 0x80000000:
                value -= 0x100000000
            packed[word, row] = value
    return packed


def _reference_e2m_stage_one(weight, iters):
    """Independent expression-based Stage I reference for bitwise parity."""

    w = weight.float()
    mu = w.mean(dim=1)
    centered = w - mu[:, None]
    delta = 0.75 * centered.abs().mean(dim=1)
    trits = torch.sign(centered) * (centered.abs() > delta[:, None])
    support = trits.abs().sum(dim=1).clamp_min(1e-8)
    alpha = (trits * centered).sum(dim=1) / support
    recon = alpha[:, None] * trits + mu[:, None]
    for _ in range(iters):
        mu = mu + (w - recon).mean(dim=1)
        centered = w - mu[:, None]
        support = trits.abs().sum(dim=1).clamp_min(1e-8)
        alpha = (trits * centered).sum(dim=1) / support
        threshold = 0.5 * alpha.abs()
        trits = torch.sign(centered) * (centered.abs() > threshold[:, None])
        recon = alpha[:, None] * trits + mu[:, None]
    centered = w - mu[:, None]
    support = trits.abs().sum(dim=1).clamp_min(1e-8)
    alpha = (trits * centered).sum(dim=1) / support
    recon = alpha[:, None] * trits + mu[:, None]
    return trits, alpha, mu, recon


def test_unpack_trits_boundary_codes_and_scratch(device):
    in_features = out_features = 2048
    trits = torch.zeros((out_features, in_features), dtype=torch.int8)
    # Boundary rows: all three valid codes, plus alternating patterns.
    trits[0] = -1
    trits[1] = 0
    trits[2] = 1
    trits[3::4, ::4] = 1
    trits[4::4, 1::4] = -1
    trits[5::4, 2::4] = 1
    trits[6::4, 3::4] = -1
    packed = pack_trits(trits).to(device)

    peak, decoded = _peak_mib(lambda: unpack_trits(packed, in_features), packed)
    assert torch.equal(decoded, trits.to(device))
    assert peak <= 32, f"unpack_trits peak {peak:.1f} MiB exceeds 32 MiB"

    # A column-sliced view keeps the non-contiguous stride case honest.
    padded = torch.zeros(
        (in_features // TRITS_PER_WORD, out_features + 1),
        dtype=torch.int32,
        device=device,
    )
    padded[:, :out_features] = packed
    assert torch.equal(
        unpack_trits(padded[:, :out_features], in_features),
        trits.to(device),
    )

    # The unused code 3 still decodes to 2 (codes - TERNARY_OFFSET).
    invalid = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    decoded_invalid = unpack_trits(invalid, TRITS_PER_WORD)
    assert torch.equal(
        decoded_invalid,
        torch.full((1, TRITS_PER_WORD), 2, dtype=torch.int8, device=device),
    )


def test_pack_trits_bounds_widening_scratch_and_matches_oracle(device):
    rows, cols = 1024, 2048
    generator = torch.Generator().manual_seed(20261231)
    trits = torch.randint(-1, 2, (rows, cols), dtype=torch.int8, generator=generator)
    trits = trits.to(device)

    peak, packed = _peak_mib(lambda: pack_trits(trits), trits)
    assert peak <= 12, f"pack_trits peak {peak:.1f} MiB exceeds 12 MiB"
    expected_head = _reference_pack_trits(trits[:4].cpu()).to(device)
    assert torch.equal(packed[:, :4], expected_head)
    assert torch.equal(unpack_trits(packed, cols), trits)


def test_e2m_atq_bounds_stage_one_scratch_and_matches_reference(device):
    rows, cols = 512, 4096
    generator = torch.Generator().manual_seed(20261232)
    weight = (torch.randn(rows, cols, generator=generator) * 0.5).to(device)
    peak, actual = _peak_mib(lambda: e2m_atq(weight, None, iters=4), weight)
    assert peak <= 42, f"e2m_atq peak {peak:.1f} MiB exceeds 42 MiB"
    expected = _reference_e2m_stage_one(weight, 4)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


def test_twla_block_quantize_reuses_weight_storage_for_reconstruction(device):
    rows, cols = 512, 2048
    generator = torch.Generator().manual_seed(20261233)
    weight = (torch.randn(rows, cols, generator=generator) * 0.5).to(device)
    original = weight.clone()
    kwargs = {
        "group_size": -1,
        "blocksize": cols,
        "e2m_iters": 4,
        "metadata_dtype": torch.float16,
    }
    peak, result = _peak_mib(
        lambda: twla_block_quantize(weight, None, None, **kwargs), weight
    )
    assert peak <= 28, f"twla_block_quantize peak {peak:.1f} MiB exceeds 28 MiB"
    assert torch.equal(weight, original), "twla_block_quantize mutated its input"
    groups = torch.arange(cols, device=device) // cols
    expected = (
        result["trits"].float() * result["scales"][:, groups]
        + result["shifts"][:, groups]
    )
    assert torch.equal(result["reconstruction"], expected)


def test_quantize_activation_bounds_padded_buffer_scratch(device):
    rows, cols = 512, 4100
    generator = torch.Generator().manual_seed(20261234)
    x = (torch.randn(rows, cols, generator=generator) * 2.0).to(
        device=device, dtype=torch.float16
    )
    peak, actual = _peak_mib(
        lambda: quantize_activation(x, 4, group_size=128), x
    )
    assert peak <= 16, f"padded activation peak {peak:.1f} MiB exceeds 16 MiB"
    expected = _reference_quantize(x.cpu(), 4, 128).to(device)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("group_size", [128, -1])
def test_dequantize_weight_matches_oracle_with_bounded_scratch(device, group_size):
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, 2048, 2048, group_size
    )
    expected = _oracle_weight(trits, scales, shifts, g_idx).to(device)

    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
    )
    peak, actual = _peak_mib(kernel.dequantize_weight, *buffers)
    assert torch.equal(actual, expected)
    assert peak <= 40, f"dequantize_weight peak {peak:.1f} MiB exceeds 40 MiB"

    for dtype in (torch.float16, torch.float64):
        assert torch.equal(
            kernel.dequantize_weight(dtype=dtype), expected.to(dtype)
        )


def test_effective_weight_reuses_dequantized_buffer(device):
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, 2048, 2048, 128, kotms=True
    )
    expected = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    # Identity rotation factors keep the oracle exact while still executing
    # both Kronecker products and the owned-buffer reuse.

    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
        kernel.twla_l,
        kernel.twla_r,
    )
    peak, actual = _peak_mib(kernel.effective_weight, *buffers)
    assert torch.equal(actual, expected)
    assert peak <= 48, f"effective_weight peak {peak:.1f} MiB exceeds 48 MiB"


@pytest.mark.parametrize(
    ("group_size", "bound_mib"),
    [(-1, 40), (128, 3)],
    ids=["per_channel", "grouped"],
)
def test_portable_forward_tiles_wide_groups_with_bounded_scratch(
    device, monkeypatch, group_size, bound_mib
):
    in_features = out_features = 2048
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, in_features, out_features, group_size
    )
    rows = 8
    x = torch.randn(
        rows, in_features, device=device, dtype=torch.float16
    )
    # Force the portable Torch fallback on CUDA as well.
    monkeypatch.setattr(twla_module, "_twla_gpu_gemm", lambda: None)
    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
    )

    with torch.inference_mode():
        peak, actual = _peak_mib(lambda: kernel(x), x, *buffers)

    weight = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    expected = (x.double() @ weight.double().t()).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert peak <= bound_mib, (
        f"portable forward peak {peak:.1f} MiB exceeds {bound_mib} MiB"
    )


def test_quantize_activation_bounds_scratch_and_preserves_input(device):
    x = torch.randn(512, 4096, device=device, dtype=torch.float16)
    original = x.clone()

    peak, actual = _peak_mib(
        lambda: quantize_activation(x, 4, 1.0, group_size=128), x
    )
    expected = _reference_quantize(x, 4, 128)
    assert torch.equal(actual, expected)
    assert torch.equal(x, original), "activation quantization mutated its input"
    assert peak <= 20, f"quantize_activation peak {peak:.1f} MiB exceeds 20 MiB"

    x32 = torch.randn(128, 512, device=device, dtype=torch.float32)
    original32 = x32.clone()
    _peak_mib(lambda: quantize_activation(x32, 8, 1.0, group_size=64), x32)
    assert torch.equal(x32, original32), "FP32 input was mutated"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
@pytest.mark.parametrize(
    ("kotms", "act_bits", "bound_mib"),
    [(True, 16, 80), (False, 4, 96)],
    ids=["fp16-rotation", "activation-quantization"],
)
def test_fused_forward_bounds_activation_scratch(kotms, act_bits, bound_mib):
    _require_fused_family()
    device = torch.device("cuda")
    in_features, out_features = 4096, 1024
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device,
        in_features,
        out_features,
        128,
        kotms=kotms,
        act_bits=act_bits,
    )
    rows = 2048
    x = torch.randn(rows, in_features, device=device, dtype=torch.float16)
    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
        kernel.twla_l,
        kernel.twla_r,
    )

    with torch.inference_mode():
        peak, actual = _peak_mib(lambda: kernel(x), x, *buffers)

    weight = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    if act_bits < 16:
        activations = _reference_quantize(x, act_bits, 128)
    else:
        activations = x
    expected = (activations.double() @ weight.double().t()).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert peak <= bound_mib, (
        f"fused forward peak {peak:.1f} MiB exceeds {bound_mib} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
def test_wide_column_narrowing_bounds_mask_scratch():
    """Wide rows need no full activation-sized boolean masks."""

    from gptqmodel.nn_modules.qlinear.twla_cuda import narrow_rotated_activations

    torch.manual_seed(20261228)
    rows, columns = 512, 65537
    x = torch.randn(rows, columns, device="cuda", dtype=torch.float32)
    x[1, 0] = 1e6
    x[2, columns // 2] = 2.0**-25
    x[3, columns - 1] = 1e6

    peak, (narrowed, wide_rows) = _peak_mib(
        lambda: narrow_rotated_activations(x), x
    )
    expected_narrowed = x.to(torch.float16)
    expected_wide = (
        torch.isinf(expected_narrowed)
        | (x.ne(0) & expected_narrowed.eq(0))
    ).any(dim=1)
    assert torch.equal(narrowed, expected_narrowed)
    assert torch.equal(wide_rows, expected_wide)
    assert peak <= 140, (
        f"wide-column narrowing peak {peak:.1f} MiB exceeds 140 MiB"
    )


@pytest.mark.parametrize("shape", [(0, 8), (4, 0), (4, 8193)])
def test_portable_narrowing_handles_empty_and_strided_rows(shape):
    from gptqmodel.nn_modules.qlinear.twla_cuda import narrow_rotated_activations

    x = torch.randn(shape[::-1]).t()
    if x.numel():
        x[0, 0] = -0.0
        x[1, 0] = 65520.0
        x[2, -1] = -2.0**-25
        x[3, 0] = float("nan")
    expected = x.half()
    flags = (expected.isinf() | (expected.eq(0) & x.ne(0))).any(dim=1)
    actual = narrow_rotated_activations(x)
    torch.testing.assert_close(actual, (expected, flags), rtol=0, atol=0, equal_nan=True)
    assert actual[0].is_contiguous()


@pytest.mark.parametrize("dev_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_torch_fallback_bounds_rank_one_feedback_scratch(dev_name, monkeypatch):
    """The Torch feedback fallback must chunk its rank-one update product."""

    from gptqmodel.quantization import twla as quant_twla
    from gptqmodel.quantization.twla import twla_block_quantize

    device = torch.device(dev_name)
    rows, cols, block = 4096, 2048, 1024
    generator = torch.Generator().manual_seed(181)
    weight = (torch.randn(rows, cols, generator=generator) * 0.1).to(device)

    # Stub E2M so the probe isolates the feedback fallback.
    trits = torch.zeros(rows, block, dtype=torch.float32, device=device)
    alpha = torch.zeros(rows, dtype=torch.float32, device=device)
    mu = torch.zeros(rows, dtype=torch.float32, device=device)
    recon = torch.zeros(rows, block, dtype=torch.float32, device=device)

    def stub_e2m(weight, second_moment=None, *, iters=0, **kwargs):
        return trits, alpha, mu, recon

    monkeypatch.setattr(quant_twla, "e2m_atq", stub_e2m)

    matrix = torch.randn(cols, cols, generator=generator).to(device)
    valid_factor = torch.linalg.cholesky(
        torch.cholesky_inverse(
            torch.linalg.cholesky(matrix @ matrix.t() + torch.eye(cols, device=device))
        ),
        upper=True,
    )
    zero_factor = torch.zeros_like(valid_factor)

    def peak_mib(factor):
        return _peak_mib(
            lambda: twla_block_quantize(
                weight,
                None,
                factor,
                group_size=block,
                blocksize=block,
                e2m_iters=0,
                use_native_feedback=False,
            ),
            weight,
            factor,
            trits,
            alpha,
            mu,
            recon,
        )[0]

    baseline = peak_mib(zero_factor)
    bounded = peak_mib(valid_factor)
    growth = bounded - baseline
    # The unchunked update peaks at rows x 1023 x 4 = 16 MiB; the 8 MiB row
    # budget keeps the added transient below 10 MiB.
    assert growth <= 10.0, (
        f"Torch feedback rank-one scratch grew peak by {growth:.1f} MiB"
    )


def test_portable_per_channel_forward_bounds_weight_plane_scratch(device, monkeypatch):
    """A wide per-channel layer must not materialize its full FP32 weight."""

    in_features = out_features = 4096
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, in_features, out_features, -1
    )
    rows = 4
    x = torch.randn(rows, in_features, device=device, dtype=torch.float32)
    monkeypatch.setattr(twla_module, "_twla_gpu_gemm", lambda: None)
    buffers = (kernel.qweight, kernel.scales, kernel.shifts, kernel.g_idx)

    with torch.inference_mode():
        peak, actual = _peak_mib(lambda: kernel(x), x, *buffers)

    weight = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    expected = (x.double() @ weight.double().t()).to(x.dtype)
    error = (actual.double() - expected.double()).norm() / expected.double().norm()
    assert bool(error <= 1e-6), f"normalized oracle error {float(error):.3e} exceeds 1e-6"
    assert actual.dtype is x.dtype
    assert peak <= 56, (
        f"per-channel portable forward peak {peak:.1f} MiB exceeds 56 MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fused_kotms_prefill_bounds_rotation_scratch(dtype):
    """Chunked KOTMS rotation bounds the full FP32 activation planes."""

    _require_fused_family()
    device = torch.device("cuda")
    in_features, out_features = 16384, 1024
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, in_features, out_features, 128, kotms=True
    )
    rows = 2048
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
        kernel.twla_l,
        kernel.twla_r,
    )

    with torch.inference_mode():
        peak, actual = _peak_mib(lambda: kernel(x), x, *buffers)

    weight = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    expected = (x.double() @ weight.double().t()).to(x.dtype)
    error = (actual.double() - expected.double()).norm() / expected.double().norm()
    if dtype == torch.float32:
        assert bool(error <= 1e-6), (
            f"normalized oracle error {float(error):.3e} exceeds 1e-6"
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
        assert bool(error <= 1e-4), (
            f"FP16 normalized oracle error {float(error):.3e} exceeds 1e-4"
        )
    assert peak <= 180, (
        f"fused KOTMS forward peak {peak:.1f} MiB exceeds 180 MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
def test_fused_activation_quantization_prefill_bounds_work_plane_scratch():
    """A large activation quantizer work plane is split into bounded rows."""

    _require_fused_family()
    device = torch.device("cuda")
    in_features, out_features = 16384, 1024
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, in_features, out_features, 128, act_bits=4
    )
    rows = 2048
    x = torch.randn(rows, in_features, device=device, dtype=torch.float16)
    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
    )

    with torch.inference_mode():
        peak, actual = _peak_mib(lambda: kernel(x), x, *buffers)

    weight = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    activations = _reference_quantize(x, 4, 128)
    expected = (activations.double() @ weight.double().t()).to(x.dtype)
    error = (actual.double() - expected.double()).norm() / expected.double().norm()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert bool(error <= 1e-4), (
        f"FP16 normalized oracle error {float(error):.3e} exceeds 1e-4"
    )
    assert peak <= 150, (
        f"fused activation-quant forward peak {peak:.1f} MiB exceeds 150 MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
def test_twla_gemm_fp16_rotation_bounds_narrow_plane():
    """A standalone fp16-rotation launch bounds its FP16 narrowed plane."""

    _require_fused_family()
    from gptqmodel.nn_modules.qlinear.twla_gemm_triton import twla_gemm

    device = torch.device("cuda")
    in_features, out_features = 16384, 1024
    kernel, trits, scales, shifts, g_idx = _build_kernel(
        device, in_features, out_features, 128, kotms=True
    )
    rows = 2048
    x = torch.randn(rows, in_features, device=device, dtype=torch.float32)
    buffers = (
        kernel.qweight,
        kernel.scales,
        kernel.shifts,
        kernel.g_idx,
    )

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: twla_gemm(
                x,
                kernel.qweight,
                kernel.scales,
                kernel.shifts,
                128,
                None,
                fp16_rotation=True,
            ),
            x,
            *buffers,
        )

    weight = _oracle_weight(trits, scales, shifts, g_idx).to(device)
    expected = (x.half().double() @ weight.double().t()).to(torch.float16)
    error = (actual.double() - expected.double()).norm() / expected.double().norm()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert bool(error <= 1e-4), (
        f"FP16 normalized oracle error {float(error):.3e} exceeds 1e-4"
    )
    assert peak <= 50, (
        f"fp16-rotation GEMM peak {peak:.1f} MiB exceeds 50 MiB"
    )
