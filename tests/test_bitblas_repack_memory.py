# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory bounds and byte parity for BitBLAS repack and forward staging."""

import sys
import weakref
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear import bitblas_awq as bitblas_awq_module
from gptqmodel.nn_modules.qlinear.bitblas import (
    BitblasLinear,
    BitblasQuantizationConfig,
    _gptq_transform_codes,
    unpack_gptq_qweight,
    unpack_gptq_qzeros,
)
from gptqmodel.nn_modules.qlinear.bitblas_awq import AWQBitBlasKernel
from gptqmodel.quantization import FORMAT, METHOD, QuantizeConfig
from gptqmodel.utils import bitblas as bitblas_utils
from gptqmodel_torch.awq import AWQ_REVERSE_ORDER, reverse_awq_order, unpack_awq


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MiB = 1024 * 1024


def _stub_general_compress(codes, source_bits=4, storage_dtype=np.int8):
    values = np.asarray(codes)
    if values.dtype == np.float16:
        values = values.astype(np.int8)
    per_byte = 8 // source_bits
    packed = np.zeros((*values.shape[:-1], values.shape[-1] // per_byte), dtype=np.int8)
    for col in range(packed.shape[-1]):
        for lane in range(per_byte):
            packed[..., col] |= values[..., col * per_byte + lane] << (source_bits * lane)
    return packed.view(storage_dtype)


@pytest.fixture(autouse=True)
def _bitblas_compressor_stub(monkeypatch):
    """Let the pre-change repacker run when the BitBLAS runtime cannot import."""
    try:
        from bitblas.quantization.utils import general_compress
    except (ImportError, OSError):
        for name in ("bitblas", "bitblas.quantization", "bitblas.quantization.utils"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        monkeypatch.setattr(
            sys.modules["bitblas.quantization.utils"],
            "general_compress",
            _stub_general_compress,
            raising=False,
        )
        return _stub_general_compress
    return general_compress


def _oracle_compress(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes into BitBLAS bytes independently of repo code."""
    per_byte = 8 // bits
    values = codes.detach().cpu().to(torch.int64).numpy()
    values = values & ((1 << bits) - 1)
    packed = np.zeros((*values.shape[:-1], values.shape[-1] // per_byte), dtype=np.uint8)
    for col in range(packed.shape[-1]):
        for lane in range(per_byte):
            shifted = (values[..., col * per_byte + lane] << (bits * lane)).astype(np.uint8)
            packed[..., col] |= shifted
    return torch.from_numpy(packed.view(np.int8))


def _oracle_gptq_weight(qweight: torch.Tensor, bits: int, remap: bool) -> torch.Tensor:
    """Decode GPTQ INT32 words and pack BitBLAS bytes with independent NumPy math."""
    words = qweight.detach().cpu().to(torch.int64).numpy() & 0xFFFFFFFF
    per_word = 32 // bits
    rows, cols = words.shape[1], words.shape[0]
    codes = np.empty((rows, cols * per_word), dtype=np.int64)
    mask = (1 << bits) - 1
    for lane in range(per_word):
        codes[:, lane::per_word] = (words.T >> (bits * lane)) & mask
    if remap:
        codes ^= 1 << (bits - 1)
    return _oracle_compress(torch.from_numpy(codes), bits)


def _oracle_gptq_zeros(qzeros: torch.Tensor, bits: int, requires_v2: bool, format_id: int) -> torch.Tensor:
    """Decode GPTQ zero-point words with independent NumPy math."""
    words = qzeros.detach().cpu().to(torch.int64).numpy() & 0xFFFFFFFF
    per_word = 32 // bits
    mask = (1 << bits) - 1
    codes = np.empty((words.shape[0], words.shape[1] * per_word), dtype=np.int64)
    for lane in range(per_word):
        codes[:, lane::per_word] = (words >> (bits * lane)) & mask
    if requires_v2 and format_id == 1:
        codes = (codes + 1) & mask
    return _oracle_compress(torch.from_numpy(codes), bits)


def _oracle_unpack_zeros(qzeros: torch.Tensor, bits: int, is_gptq_v2: bool) -> torch.Tensor:
    """Decode packed GPTQ zero-point words without repo unpack helpers."""
    words = qzeros.detach().cpu().to(torch.int64).numpy() & 0xFFFFFFFF
    per_word = 32 // bits
    mask = (1 << bits) - 1
    codes = np.empty((words.shape[0], words.shape[1] * per_word), dtype=np.int64)
    for lane in range(per_word):
        codes[:, lane::per_word] = (words >> (bits * lane)) & mask
    if not is_gptq_v2:
        codes += 1
    return torch.from_numpy(codes)


def _oracle_awq_weight(qweight: torch.Tensor, qzeros: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack AWQ with the legacy gptqmodel_torch path and compress independently."""
    intweight, intzeros = unpack_awq(qweight.detach().cpu(), qzeros.detach().cpu(), bits)
    intweight, intzeros = reverse_awq_order(intweight, intzeros, bits)
    mask = (1 << bits) - 1
    weight_codes = (intweight & mask).to(torch.int8).t().contiguous()
    zeros_codes = (intzeros & mask).to(torch.int8).contiguous()
    return _oracle_compress(weight_codes, bits), _oracle_compress(zeros_codes, bits)


def _oracle_awq_codes_and_zeros(qweight: torch.Tensor, qzeros: torch.Tensor, bits: int):
    """Decode AWQ four-bit words with independent NumPy shifts.

    The weight fallback path feeds unpacked INT8 codes to ``weight_transform``,
    so the expected weight is the unpacked ``(out, in)`` code plane; zero
    points always take the compressed ``(groups, out / 2)`` byte layout.
    """
    assert bits == 4
    words = qweight.detach().cpu().numpy().view(np.uint32)
    in_features, out_words = words.shape
    out_features = out_words * 8
    codes = np.empty((out_features, in_features), dtype=np.uint8)
    for lane, source in enumerate(AWQ_REVERSE_ORDER):
        codes[lane::8] = ((words >> (bits * source)) & 0xF).T

    zero_words = qzeros.detach().cpu().numpy().view(np.uint32)
    groups, zero_out_words = zero_words.shape
    zero_codes = np.empty((groups, zero_out_words * 8), dtype=np.uint8)
    for lane, source in enumerate(AWQ_REVERSE_ORDER):
        zero_codes[:, lane::8] = (zero_words >> (bits * source)) & 0xF
    zero_packed = zero_codes[:, 0::2] | (zero_codes[:, 1::2] << 4)
    return torch.from_numpy(codes.view(np.int8)), torch.from_numpy(zero_packed.view(np.int8))


def _oracle_awq_pack_bytes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
    bits: int,
):
    """Independent NumPy reference for the AWQ affine code and byte layout."""
    out_features, in_features = weight.shape
    groups = in_features // group_size
    w = weight.detach().cpu().to(torch.float64).numpy()
    s = scales.detach().cpu().to(torch.float64).numpy()[:, :groups]
    z = zeros.detach().cpu().to(torch.float64).numpy()[:, :groups]
    grouped = w.reshape(out_features, groups, group_size)
    codes = np.rint(grouped / s[:, :, None] + z[:, :, None])
    codes = np.clip(codes, 0, (1 << bits) - 1).astype(np.uint8)
    codes = codes.reshape(out_features, in_features)
    elems_per_byte = 8 // bits
    packed_weight = np.zeros((out_features, in_features // elems_per_byte), dtype=np.uint8)
    for lane in range(elems_per_byte):
        packed_weight |= codes[:, lane::elems_per_byte] << (bits * lane)

    zero_codes = np.rint(zeros.detach().cpu().to(torch.float64).numpy().T).astype(np.int64)
    zero_codes = np.clip(zero_codes, 0, (1 << bits) - 1).astype(np.uint8)
    packed_zeros = np.zeros((groups, out_features // elems_per_byte), dtype=np.uint8)
    for lane in range(elems_per_byte):
        packed_zeros |= zero_codes[:, lane::elems_per_byte] << (bits * lane)
    return (
        torch.from_numpy(packed_weight.view(np.int8)),
        torch.from_numpy(packed_zeros.view(np.int8)),
    )


def _oracle_awq_affine_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
    bits: int,
) -> torch.Tensor:
    """Independent NumPy AWQ affine codes in the uncompressed ``(out, in)`` layout."""
    out_features, in_features = weight.shape
    groups = in_features // group_size
    w = weight.detach().cpu().to(torch.float64).numpy()
    s = scales.detach().cpu().to(torch.float64).numpy()[:, :groups]
    z = zeros.detach().cpu().to(torch.float64).numpy()[:, :groups]
    grouped = w.reshape(out_features, groups, group_size)
    codes = np.rint(grouped / s[:, :, None] + z[:, :, None])
    codes = np.clip(codes, 0, (1 << bits) - 1).astype(np.uint8)
    return torch.from_numpy(codes.reshape(out_features, in_features).view(np.int8))


def _oracle_gptq_codes(qweight: torch.Tensor, bits: int, remap: bool) -> torch.Tensor:
    """Decode GPTQ words into the unpacked ``(out, in)`` INT8 code plane."""
    words = qweight.detach().cpu().to(torch.int64).numpy() & 0xFFFFFFFF
    per_word = 32 // bits
    rows, cols = words.shape[1], words.shape[0]
    codes = np.empty((rows, cols * per_word), dtype=np.int64)
    mask = (1 << bits) - 1
    for lane in range(per_word):
        codes[:, lane::per_word] = (words.T >> (bits * lane)) & mask
    if remap:
        codes ^= 1 << (bits - 1)
    return torch.from_numpy((codes & 0xFF).astype(np.uint8).view(np.int8))


def _make_target(cls, *, bits, group_size, dtype=torch.float16, device="cpu", weight_transform=None):
    module = object.__new__(cls)
    torch.nn.Module.__init__(module)
    module.bits = bits
    module.group_size = group_size
    module.TORCH_DTYPE = dtype
    module._compute_dtype = torch.float16 if dtype == torch.bfloat16 else dtype
    module.quant_config = BitblasQuantizationConfig(bits, group_size, False, False, torch_dtype=module.compute_dtype)
    module.bitblas_matmul = SimpleNamespace(weight_transform=weight_transform)
    module.bias = None
    module.adapter = None
    module.register_buffer("qweight", torch.empty(0, dtype=torch.int8, device=device))
    module.register_buffer("scales", torch.empty(0, dtype=module.compute_dtype, device=device))
    module.register_buffer("qzeros", torch.empty(0, dtype=torch.int8, device=device))
    return module


def _make_gptq_source(*, in_features, out_features, bits, group_size, device):
    pack = 32 // bits
    groups = in_features // group_size
    gen = torch.Generator().manual_seed(11)
    qweight = torch.randint(
        -(1 << 31), (1 << 31) - 1, (in_features // pack, out_features), generator=gen, dtype=torch.int32
    ).to(device)
    qzeros = torch.randint(
        -(1 << 31), (1 << 31) - 1, (groups, out_features // pack), generator=gen, dtype=torch.int32
    ).to(device)
    scales = torch.rand(groups, out_features, generator=gen, dtype=torch.float32).half().to(device)
    return SimpleNamespace(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bias=None,
        REQUIRES_FORMAT_V2=False,
        qzero_format=lambda: 2,
    )


def _make_awq_source(*, in_features, out_features, group_size, device):
    groups = in_features // group_size
    gen = torch.Generator().manual_seed(17)
    qweight = torch.randint(
        -(1 << 31), (1 << 31) - 1, (in_features, out_features // 8), generator=gen, dtype=torch.int32
    ).to(device)
    qzeros = torch.randint(
        -(1 << 31), (1 << 31) - 1, (groups, out_features // 8), generator=gen, dtype=torch.int32
    ).to(device)
    scales = torch.rand(groups, out_features, generator=gen, dtype=torch.float32).half().to(device)
    return SimpleNamespace(qweight=qweight, qzeros=qzeros, scales=scales, bias=None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("in_features,out_features", [(16, 16), (128, 64)])
def test_bitblas_gptq_repack_matches_oracle(device, bits, in_features, out_features):
    group_size = 16 if in_features == 16 else 32
    source = _make_gptq_source(
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        device=device,
    )
    module = _make_target(BitblasLinear, bits=bits, group_size=group_size, device=device)
    module.repack_from_gptq(source)

    expected_weight = _oracle_gptq_weight(source.qweight, bits, remap=False)
    expected_zeros = _oracle_gptq_zeros(source.qzeros, bits, requires_v2=False, format_id=2)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), source.scales.t().cpu().to(module.scales.dtype))
    assert module.qweight.dtype == torch.int8
    assert module.qzeros.dtype == torch.int8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_bitblas_gptq_symmetric_remap_matches_oracle(device, bits):
    in_features, out_features, group_size = 64, 32, 32
    source = _make_gptq_source(
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        device=device,
    )
    source.qzeros.zero_()
    source.qzero_format = lambda: 1

    module = _make_target(BitblasLinear, bits=bits, group_size=group_size, device=device)
    module.quant_config = BitblasQuantizationConfig(bits, group_size, False, True, torch_dtype=module.compute_dtype)
    module.repack_from_gptq(source)

    expected_weight = _oracle_gptq_weight(source.qweight, bits, remap=True)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert module.qzeros.numel() == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("in_features,out_features,groups", [(64, 64, 2), (32, 32, 1), (128, 16, 2)])
def test_bitblas_awq_repack_matches_oracle(device, in_features, out_features, groups):
    group_size = in_features // groups
    source = _make_awq_source(in_features=in_features, out_features=out_features, group_size=group_size, device=device)
    module = _make_target(AWQBitBlasKernel, bits=4, group_size=group_size, device=device)
    module.repack_from_awq(source)

    expected_weight, expected_zeros = _oracle_awq_weight(source.qweight, source.qzeros, bits=4)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), source.scales.t().cpu().to(module.scales.dtype))


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_repack_weight_transform_fallback_preserves_codes(device):
    in_features, out_features, group_size = 128, 64, 64

    gptq_source = _make_gptq_source(
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=group_size,
        device=device,
    )
    gptq_module = _make_target(
        BitblasLinear,
        bits=4,
        group_size=group_size,
        device=device,
        weight_transform=lambda codes: codes,
    )
    gptq_module.repack_from_gptq(gptq_source)
    expected_codes = unpack_gptq_qweight(gptq_source.qweight.detach().T.contiguous().view(torch.int8), 4).contiguous()
    assert torch.equal(gptq_module.qweight.cpu(), expected_codes.cpu())

    awq_source = _make_awq_source(
        in_features=in_features, out_features=out_features, group_size=group_size, device=device
    )
    awq_module = _make_target(
        AWQBitBlasKernel,
        bits=4,
        group_size=group_size,
        device=device,
        weight_transform=lambda codes: codes,
    )
    awq_module.repack_from_awq(awq_source)
    intweight, intzeros = unpack_awq(awq_source.qweight.detach().cpu(), awq_source.qzeros.detach().cpu(), 4)
    intweight, intzeros = reverse_awq_order(intweight, intzeros, 4)
    expected_codes = intweight.bitwise_and(0xF).to(torch.int8).t().contiguous()
    _, expected_zeros = _oracle_awq_weight(awq_source.qweight, awq_source.qzeros, 4)
    assert torch.equal(awq_module.qweight.cpu(), expected_codes)
    assert torch.equal(awq_module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_gptq_repack_peak_memory_bounded():
    in_features = out_features = 4096
    source = _make_gptq_source(
        in_features=in_features, out_features=out_features, bits=4, group_size=128, device="cuda"
    )
    module = _make_target(BitblasLinear, bits=4, group_size=128, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.repack_from_gptq(source)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert peak <= 16 * MiB, f"GPTQ repack peak {peak / MiB:.2f} MiB exceeds 16 MiB"

    expected_weight = _oracle_gptq_weight(source.qweight, 4, remap=False)
    expected_zeros = _oracle_gptq_zeros(source.qzeros, 4, requires_v2=False, format_id=2)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_awq_repack_peak_memory_bounded():
    in_features = out_features = 4096
    source = _make_awq_source(in_features=in_features, out_features=out_features, group_size=128, device="cuda")
    module = _make_target(AWQBitBlasKernel, bits=4, group_size=128, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.repack_from_awq(source)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert peak <= 16 * MiB, f"AWQ repack peak {peak / MiB:.2f} MiB exceeds 16 MiB"

    expected_weight, expected_zeros = _oracle_awq_weight(source.qweight, source.qzeros, 4)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))


class _IdentityMatmul:
    def __init__(self):
        self.seen_contiguous = None
        self.seen_shape = None

    def __call__(self, x, *rest):
        self.seen_contiguous = x.is_contiguous()
        self.seen_shape = tuple(x.shape)
        return x.clone()


class _RecordingAdapter:
    def __init__(self):
        self.seen = None

    def apply(self, *, x, out):
        self.seen = (x.dtype, out.dtype, tuple(x.shape), tuple(out.shape))
        return out


def _make_forward_module(*, dtype, compute_dtype, device="cpu", bias=None, adapter=None):
    module = object.__new__(BitblasLinear)
    torch.nn.Module.__init__(module)
    module.in_features = 32
    module.out_features = 32
    module.TORCH_DTYPE = dtype
    module._compute_dtype = compute_dtype
    module.quant_config = SimpleNamespace(with_zeros=False)
    module.bias = bias
    module.adapter = adapter
    module.register_buffer("qweight", torch.empty(1, dtype=torch.int8, device=device))
    module.register_buffer("scales", torch.empty(1, dtype=compute_dtype, device=device))
    module.register_buffer("qzeros", torch.empty(0, dtype=torch.int8, device=device))
    module.bitblas_matmul = _IdentityMatmul()
    return module


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("module_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_bitblas_forward_matches_torch_oracle(device, module_dtype, input_dtype, with_bias):
    in_features = out_features = 32
    rows = 3
    compute_dtype = torch.float16 if module_dtype == torch.bfloat16 else module_dtype
    storage = torch.randn(rows * 2, in_features, dtype=torch.float32).to(device=device, dtype=input_dtype)
    x = storage[::2]
    bias = torch.randn(out_features, dtype=compute_dtype, device=device) if with_bias else None
    module = _make_forward_module(dtype=module_dtype, compute_dtype=compute_dtype, device=device, bias=bias)

    actual = module(x)
    assert module.bitblas_matmul.seen_contiguous is True
    assert module.bitblas_matmul.seen_shape == (rows, in_features)
    assert actual.dtype == input_dtype

    expected = x.to(compute_dtype).contiguous().clone()
    if bias is not None:
        expected = expected + bias
    expected = expected.view(rows, out_features)
    if expected.dtype != input_dtype:
        expected = expected.to(input_dtype)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_forward_adapter_receives_module_dtype(device):
    module = _make_forward_module(
        dtype=torch.bfloat16, compute_dtype=torch.float16, device=device, adapter=_RecordingAdapter()
    )
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16, device=device)
    out = module(x)
    assert module.adapter.seen == (
        torch.bfloat16,
        torch.float16,
        (2, 3, 32),
        (2, 3, 32),
    )
    assert out.dtype == torch.bfloat16
    expected = x.reshape(-1, 32).to(torch.float16).to(torch.bfloat16).view(2, 3, 32)
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_forward_strided_bf16_peak_memory_bounded():
    rows = 2048
    in_features = out_features = 4096
    storage = torch.randn(rows * 2, in_features, dtype=torch.bfloat16, device="cuda")
    x = storage[::2]
    module = _make_forward_module(dtype=torch.bfloat16, compute_dtype=torch.float16, device="cuda")
    module.out_features = out_features

    warmup = module(x)
    del warmup
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert peak <= 40 * MiB, f"strided bf16 forward peak {peak / MiB:.2f} MiB exceeds 40 MiB"
    assert module.bitblas_matmul.seen_contiguous is True

    expected = x.to(torch.float16).to(torch.bfloat16)
    assert torch.equal(out, expected)
    del out, expected
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == base


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("is_gptq_v2", [False, True])
def test_bitblas_unpack_qzeros_matches_numpy_oracle(device, bits, is_gptq_v2):
    gen = torch.Generator().manual_seed(bits * 13 + int(is_gptq_v2))
    qzeros = torch.randint(-(1 << 31), (1 << 31) - 1, (7, 9), generator=gen, dtype=torch.int32).to(device)
    actual = unpack_gptq_qzeros(qzeros, bits, is_gptq_v2=is_gptq_v2)
    expected = _oracle_unpack_zeros(qzeros, bits, is_gptq_v2)
    assert actual.dtype == (torch.int16 if bits > 7 else torch.int8)
    assert torch.equal(actual.cpu().to(torch.int32), expected.to(torch.int32))


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_unpack_qzeros_8bit_endpoints(device):
    values = torch.tensor([[0, 1, 127, 128, 200, 254, 255, 7]], dtype=torch.int32, device=device)
    packed = torch.zeros((1, 2), dtype=torch.int32, device=device)
    for lane in range(4):
        packed |= (values[:, lane::4].to(torch.int32) & 0xFF) << (8 * lane)
    v2 = unpack_gptq_qzeros(packed, 8, is_gptq_v2=True)
    v1 = unpack_gptq_qzeros(packed, 8, is_gptq_v2=False)
    assert torch.equal(v2, values.to(torch.int16))
    assert torch.equal(v1, values.to(torch.int16) + 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("v2", [False, True])
def test_bitblas_unpack_strided_byte_zeros(device, v2):
    words = torch.arange(512 * 512, dtype=torch.int32, device=device).reshape(512, 512).t()
    packed = words * 65537
    assert not packed.is_contiguous()
    if packed.is_cuda:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    result = unpack_gptq_qzeros(packed, 8, is_gptq_v2=v2)
    if packed.is_cuda:
        scratch = torch.cuda.max_memory_allocated() - base - result.nbytes
        assert scratch <= 4096, scratch
    assert torch.equal(result.cpu(), _oracle_unpack_zeros(packed.contiguous(), 8, v2))


def _convert_qcfg():
    return QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        format=FORMAT.BITBLAS,
        method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )


class _SourceQuantLinear(nn.Module):
    def __init__(self, *, layer_bytes: int = 0, device: str | None = None):
        super().__init__()
        self.in_features = 32
        self.out_features = 64
        self.bias = None
        if layer_bytes:
            self.weight = torch.empty(layer_bytes, dtype=torch.uint8, device=device)


class _ReplacementBitblas(nn.Module):
    def __init__(self, *, layer_bytes: int = 0, device: str | None = None, **kwargs):
        super().__init__()
        self.in_features = kwargs["in_features"]
        self.out_features = kwargs["out_features"]
        self.bias = None
        if layer_bytes:
            self.packed = torch.empty(layer_bytes, dtype=torch.uint8, device=device)


def test_convert_to_bitblas_releases_source_modules_incrementally(monkeypatch):
    model = nn.Module()
    for index in range(3):
        setattr(model, f"proj{index}", _SourceQuantLinear())
    first_source = weakref.ref(model.proj0)
    released = []

    def replacement(**kwargs):
        # This runs while the source layer for the current name is still
        # installed, so only earlier source layers should already be gone.
        released.append(first_source() is None)
        return _ReplacementBitblas(**kwargs)

    monkeypatch.setattr(bitblas_utils, "_select_bitblas_kernel_class", lambda qcfg: replacement)
    bitblas_utils.convert_to_bitblas(model, _SourceQuantLinear, _convert_qcfg(), repack=False, dtype=torch.bfloat16)

    assert released == [False, True, True], "convert_to_bitblas kept every source layer alive until the loop ended"
    assert first_source() is None
    assert all(isinstance(getattr(model, f"proj{index}"), _ReplacementBitblas) for index in range(3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_convert_to_bitblas_peak_memory_bounded(monkeypatch):
    layer_bytes = 4 * MiB
    layers = 6
    model = nn.Module()
    for index in range(layers):
        setattr(
            model,
            f"proj{index}",
            _SourceQuantLinear(layer_bytes=layer_bytes, device="cuda"),
        )

    def replacement(**kwargs):
        return _ReplacementBitblas(layer_bytes=layer_bytes, device="cuda", **kwargs)

    monkeypatch.setattr(bitblas_utils, "_select_bitblas_kernel_class", lambda qcfg: replacement)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    bitblas_utils.convert_to_bitblas(model, _SourceQuantLinear, _convert_qcfg(), repack=False, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    # The old loop held all six source layers while building all six
    # replacements, so it peaked at 24 MiB above the baseline.  With
    # per-layer release only the layer being replaced is live.
    assert peak <= 2 * layer_bytes, f"BitBLAS conversion peaked at {peak / MiB:.2f} MiB above baseline"
    assert all(isinstance(getattr(model, f"proj{index}"), _ReplacementBitblas) for index in range(layers))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("zero_dtype", [torch.int32, torch.float32], ids=["int", "float"])
def test_bitblas_awq_pack_matches_oracle_across_tiles(device, zero_dtype):
    in_features, out_features, group_size = 1024, 2064, 128
    groups = in_features // group_size
    out_idx = torch.arange(out_features)
    grp_idx = torch.arange(groups)
    zeros = ((out_idx[:, None] + grp_idx[None, :]) % 8).to(zero_dtype)
    scales = torch.full((out_features, groups), 0.25, dtype=torch.float16)
    col_group = torch.arange(in_features) // group_size
    z_exp = zeros[:, col_group].to(torch.int64)
    linear_idx = torch.arange(out_features * in_features).reshape(out_features, in_features)
    codes = z_exp + (linear_idx % (16 - z_exp))
    # quotient = k + 0.25 with scale 0.25: every value is exact in FP16.
    weight = (((codes - z_exp).to(torch.float32) * 0.25) + 0.0625).to(torch.float16)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    linear = linear.to(device)
    scales = scales.to(device)
    zeros = zeros.to(device)

    module = _make_target(AWQBitBlasKernel, bits=4, group_size=group_size, device=device)
    module.pack(linear, scales, zeros)

    expected_weight, expected_zeros = _oracle_awq_pack_bytes(linear.weight, scales, zeros, group_size, bits=4)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), scales.to(module.scales.dtype).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_awq_pack_transform_fallback_matches_oracle(device, monkeypatch):
    # Small tiles force multiple transfers and a tail tile.
    monkeypatch.setattr(bitblas_awq_module, "BITBLAS_AWQ_CODE_TILE_BYTES", 8192)
    in_features, out_features, group_size = 256, 340, 128
    groups = in_features // group_size
    out_idx = torch.arange(out_features)
    grp_idx = torch.arange(groups)
    zeros = ((out_idx[:, None] + grp_idx[None, :]) % 8).to(torch.int32)
    scales = torch.full((out_features, groups), 0.25, dtype=torch.float16)
    col_group = torch.arange(in_features) // group_size
    z_exp = zeros[:, col_group].to(torch.int64)
    linear_idx = torch.arange(out_features * in_features).reshape(out_features, in_features)
    codes = z_exp + (linear_idx % (16 - z_exp))
    weight = (((codes - z_exp).to(torch.float32) * 0.25) + 0.0625).to(torch.float16)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    linear = linear.to(device)
    scales = scales.to(device)
    zeros = zeros.to(device)

    module = _make_target(
        AWQBitBlasKernel,
        bits=4,
        group_size=group_size,
        device=device,
        weight_transform=lambda values: values,
    )
    module.pack(linear, scales, zeros)

    expected_codes = _oracle_awq_affine_codes(
        linear.weight, scales, zeros, group_size, bits=4,
    )
    _, expected_zeros = _oracle_awq_pack_bytes(
        linear.weight, scales, zeros, group_size, bits=4,
    )
    assert module.qweight.dtype == torch.int8
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), scales.to(module.scales.dtype).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_awq_repack_fallback_matches_oracle(device):
    in_features, out_features, group_size = 2048, 2048, 128
    source = _make_awq_source(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        device=device,
    )
    module = _make_target(
        AWQBitBlasKernel,
        bits=4,
        group_size=group_size,
        device=device,
        weight_transform=lambda codes: codes,
    )
    module.repack_from_awq(source)

    expected_weight, expected_zeros = _oracle_awq_codes_and_zeros(source.qweight, source.qzeros, bits=4)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), source.scales.t().to(module.scales.dtype).cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_awq_repack_fallback_chunk_tail_matches_oracle(device, monkeypatch):
    # Two-word column chunks over five packed words exercise the short tail.
    monkeypatch.setattr(bitblas_awq_module, "BITBLAS_REPACK_CHUNK_BYTES", 16384)
    monkeypatch.setattr(bitblas_awq_module, "_AWQ_HOST_DECODE_BYTES", 16384)
    in_features, out_features, group_size = 256, 40, 128
    source = _make_awq_source(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        device=device,
    )
    module = _make_target(
        AWQBitBlasKernel,
        bits=4,
        group_size=group_size,
        device=device,
        weight_transform=lambda codes: codes,
    )
    module.repack_from_awq(source)

    expected_weight, expected_zeros = _oracle_awq_codes_and_zeros(
        source.qweight, source.qzeros, bits=4,
    )
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), source.scales.t().to(module.scales.dtype).cpu())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("remap", [False, True], ids=["plain", "remap"])
def test_bitblas_gptq_repack_fallback_matches_oracle(device, bits, remap, monkeypatch):
    # Force multiple CUDA tiles with a partial final row block.
    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.bitblas.BITBLAS_REPACK_CHUNK_BYTES", 257 * 2048)
    in_features, out_features, group_size = 2048, 768, 32
    source = _make_gptq_source(
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        device=device,
    )
    module = _make_target(
        BitblasLinear,
        bits=bits,
        group_size=group_size,
        device=device,
        weight_transform=lambda codes: codes,
    )
    if remap:
        source.qzeros.zero_()
        source.qzero_format = lambda: 1
        module.quant_config = BitblasQuantizationConfig(
            bits, group_size, False, True, torch_dtype=module.compute_dtype
        )

    module.repack_from_gptq(source)

    expected_weight = _oracle_gptq_codes(source.qweight, bits, remap=remap)
    assert torch.equal(module.qweight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
    if remap:
        assert module.qzeros.numel() == 0
    else:
        expected_zeros = _oracle_gptq_zeros(source.qzeros, bits, requires_v2=False, format_id=2)
        assert torch.equal(module.qzeros.cpu().view(torch.uint8), expected_zeros.view(torch.uint8))
    assert torch.equal(module.scales.cpu(), source.scales.t().to(module.scales.dtype).cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_awq_pack_peak_memory_bounded():
    in_features = out_features = 4096
    group_size = 128
    groups = in_features // group_size
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16, device="cuda")
    scales = torch.full((out_features, groups), 0.25, dtype=torch.float16, device="cuda")
    zeros = torch.zeros((out_features, groups), dtype=torch.int32, device="cuda")
    module = _make_target(AWQBitBlasKernel, bits=4, group_size=group_size, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.pack(linear, scales, zeros)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # Only the compressed output and bounded affine scratch need to coexist.
    assert peak <= 21 * MiB, f"AWQ pack peak {peak / MiB:.2f} MiB exceeds 21 MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_awq_pack_transform_fallback_peak_memory_bounded():
    in_features = out_features = 4096
    group_size = 128
    groups = in_features // group_size
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16, device="cuda")
    scales = torch.full((out_features, groups), 0.25, dtype=torch.float16, device="cuda")
    zeros = torch.zeros((out_features, groups), dtype=torch.int32, device="cuda")
    module = _make_target(
        AWQBitBlasKernel,
        bits=4,
        group_size=group_size,
        device="cuda",
        weight_transform=lambda codes: codes,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.pack(linear, scales, zeros)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # The CPU transform input is streamed through a bounded staging buffer;
    # the transformed GPU weight is the only full-plane allocation.
    assert peak <= 18 * MiB, f"AWQ transformed pack peak {peak / MiB:.2f} MiB exceeds 18 MiB"
    assert module.qweight.dtype == torch.int8
    assert tuple(module.qweight.shape) == (out_features, in_features)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_awq_repack_fallback_peak_memory_bounded():
    in_features = out_features = 4096
    source = _make_awq_source(
        in_features=in_features,
        out_features=out_features,
        group_size=128,
        device="cuda",
    )
    module = _make_target(
        AWQBitBlasKernel,
        bits=4,
        group_size=128,
        device="cuda",
        weight_transform=lambda codes: codes,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.repack_from_awq(source)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # The CPU transform input streams to host; only the 16 MiB transformed
    # weight plane and bounded column-chunk scratch need to coexist on GPU.
    assert peak <= 18 * MiB, f"AWQ fallback peak {peak / MiB:.2f} MiB exceeds 18 MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_gptq_repack_fallback_peak_memory_bounded():
    in_features = out_features = 4096
    source = _make_gptq_source(
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=128,
        device="cuda",
    )
    module = _make_target(
        BitblasLinear,
        bits=4,
        group_size=128,
        device="cuda",
        weight_transform=lambda codes: codes[:, ::2].contiguous(),
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.repack_from_gptq(source)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # A compression-sized transform result and metadata fit below the full INT8 plane.
    assert peak <= 10 * MiB, f"GPTQ fallback peak {peak / MiB:.2f} MiB exceeds 10 MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("zeros", [False, True])
def test_bitblas_unpack_reuses_scratch(zeros):
    # Span multiple chunks and a short tail, with sign bits set in each word.
    packed = torch.full((513, 512), -2, dtype=torch.int32, device="cuda")
    unpack = unpack_gptq_qzeros if zeros else unpack_gptq_qweight
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = unpack(packed, 4)
    scratch = torch.cuda.max_memory_allocated() - base - result.nbytes
    expected = torch.full_like(result, 16 if zeros else 15)
    expected[:, ::8] -= 1
    assert torch.equal(result, expected)
    # One INT32 zero tile plus shifts, or a direct write to the weight output.
    assert scratch <= (MiB // 4 if zeros else 0) + 4096, scratch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_bitblas_awq_direct_pack_scratch():
    from gptqmodel.nn_modules.qlinear.bitblas_awq import _pack_awq_weight_direct

    # Two full tiles followed by a short tail, including negative packed words.
    source = _make_awq_source(in_features=2176, out_features=2048, group_size=128, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    packed = _pack_awq_weight_direct(source.qweight, 4)
    scratch = torch.cuda.max_memory_allocated() - base - packed.nbytes
    expected, _ = _oracle_awq_weight(source.qweight, source.qzeros, 4)
    assert torch.equal(packed.cpu(), expected)
    assert scratch <= MiB // 4, scratch


def test_bitblas_awq_pack_transformed_weights_receive_uncompressed_codes():
    linear = nn.Linear(128, 16, bias=False, dtype=torch.float16)
    codes = torch.arange(128).remainder(16).expand(16, 128)
    with torch.no_grad():
        linear.weight.copy_(codes - 8)
    module = _make_target(
        AWQBitBlasKernel, bits=4, group_size=128, weight_transform=lambda values: values,
    )
    module.pack(linear, torch.ones(16, 1), torch.full((16, 1), 8))
    assert module.qweight.dtype == torch.int8
    assert torch.equal(module.qweight, codes)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_bitblas_transform_unpack_single_word_owns_result(bits):
    words = torch.full((1, 16), -2, dtype=torch.int32)
    codes = unpack_gptq_qweight(words.t(), bits)
    expected = torch.full((16, 32 // bits), (1 << bits) - 1, dtype=torch.uint8)
    expected[:, 0] -= 1
    assert torch.equal(codes.view(torch.uint8), expected)
    codes.zero_()
    assert (words == -2).all()


@pytest.mark.parametrize("device", DEVICES)
def test_bitblas_awq_direct_pack_strided_words(device):
    words = torch.randint(-(2**31), 2**31 - 1, (9, 67), dtype=torch.int32, device=device).t()[1:]
    original = words.clone()
    zeros = torch.zeros_like(words[:1])
    codes, _ = _oracle_awq_codes_and_zeros(words, zeros, 4)
    expected = _oracle_compress(codes, 4)
    packed = bitblas_awq_module._pack_awq_weight_direct(words, 4)
    assert torch.equal(packed.cpu(), expected)
    assert torch.equal(words, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("target", ["cpu", "cuda"])
def test_bitblas_awq_transform_chunk_lifetime(target):
    # One full decode tile followed by a partial tile.
    source = _make_awq_source(in_features=2048, out_features=1152, group_size=128, device="cuda")
    shifts = bitblas_awq_module._awq_reverse_shifts(source.qweight.device, 4)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    codes = bitblas_awq_module._unpack_awq_codes_chunked(
        source.qweight, 4, transpose=True, shifts=shifts, device=torch.device(target),
    )
    scratch = torch.cuda.max_memory_allocated() - base - (codes.nbytes if codes.is_cuda else 0)
    expected, _ = _oracle_awq_codes_and_zeros(source.qweight, source.qzeros, 4)
    assert codes.device.type == target
    assert codes.is_contiguous()
    assert torch.equal(codes.cpu(), expected)
    # Host transfers overlap a 6 MiB INT32 tile and a 1.5 MiB INT8 tile.
    assert scratch <= (7.5 if target == "cpu" else 10) * MiB + 4096, scratch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("bits", [2, 4])
def test_bitblas_unpack_transposed_weight_without_copy(bits):
    words = torch.randint(-(2**31), 2**31 - 1, (512, 514), dtype=torch.int32, device="cuda")[:, 1:]
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    codes = unpack_gptq_qweight(words.t(), bits)
    scratch = torch.cuda.max_memory_allocated() - base - codes.nbytes
    assert torch.equal(codes.cpu(), _oracle_gptq_codes(words, bits, False))
    assert scratch <= 4096, scratch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_awq_affine_host_transfer_reuses_one_tile():
    rows, cols = 4097, 4096
    weight = torch.zeros((rows, cols), dtype=torch.float16, device="cuda")
    scales = torch.ones((rows, cols // 128), dtype=weight.dtype, device="cuda")
    zeros = torch.arange(rows, device="cuda", dtype=torch.int32).remainder_(13)[:, None].expand_as(scales)
    expected = zeros[:, :1].cpu().to(torch.int8).expand(rows, cols)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    codes = bitblas_awq_module._awq_affine_codes_tiled(
        weight, scales, zeros, 128, 4, compress=False, device=torch.device("cpu")
    )
    peak = torch.cuda.max_memory_allocated() - base
    assert torch.equal(codes, expected)
    # One 8 MiB FP32 tile, one 2 MiB transfer tile and small group metadata.
    assert peak <= 11 * MiB


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_bitblas_gptq_transform_balances_device_scratch(bits, monkeypatch):
    # The 257-row limit requires three transfers. A 172-row tile leaves
    # 171 rows for the last copy instead of a single row.
    cols, rows = 2048, 515
    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.bitblas.BITBLAS_REPACK_CHUNK_BYTES", 257 * cols)
    words = torch.randint(-(2**31), 2**31 - 1, (cols * bits // 32, rows), dtype=torch.int32, device="cuda")
    expected = _oracle_gptq_codes(words, bits, remap=True)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    codes = _gptq_transform_codes(words.T, bits, remap=True)
    scratch = torch.cuda.max_memory_allocated() - base
    assert codes.device.type == "cpu"
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
    assert scratch <= 172 * cols
