# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native FITQ kernels (CUDA SM80+, ROCm RDNA4) against the portable Torch module."""

import math
from dataclasses import replace

import pytest
import torch

from gptqmodel.nn_modules.qlinear.fitq import FITQCudaLinear, FITQLinear
from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.quantization.fitq import FITQQuantResult, encode_tiles, fitq_rotation_blocks, fitq_signs


def _ops():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    from gptqmodel.utils.fitq import native_ops

    ops = native_ops(torch.device("cuda", 0))
    if ops is None:
        pytest.skip("FITQ native kernels unsupported on this device")
    return ops


def _result(name, n, k, seed=0):
    code = codec.get_code(name)
    g = torch.Generator().manual_seed(seed)
    rot_in, rot_out = fitq_rotation_blocks(n, k)
    return FITQQuantResult(
        code=name,
        unit=code.default_unit,
        streams=torch.randint(-2**31, 2**31 - 1, ((n // 16) * (k // 16), code.W), generator=g, dtype=torch.int64).to(torch.int32),
        s_row=(torch.rand(n, generator=g) * 0.05 + 0.01).to(torch.float16),
        sign_in=codec.pack_signs(fitq_signs(k, seed, "in")),
        sign_out=codec.pack_signs(fitq_signs(n, seed, "out")),
        rot_in=rot_in,
        rot_out=rot_out,
    )


@pytest.mark.parametrize("name", sorted(codec.CODES))
@pytest.mark.parametrize("shape", ((1024, 2048), (48, 80), (2816, 1024)))
def test_native_matches_torch(name, shape):
    _ops()
    n, k = shape
    res = _result(name, n, k)
    lin = torch.nn.Linear(k, n, bias=True)
    ref = FITQLinear(bits=codec.get_code(name).bits, in_features=k, out_features=n, bias=True)
    nat = FITQCudaLinear(bits=codec.get_code(name).bits, in_features=k, out_features=n, bias=True)
    ref.pack(lin, fitq_result=res)
    nat.pack(lin, fitq_result=res)
    ref, nat = ref.cuda(), nat.cuda()
    for m in (1, 5, 8, 9, 33, 64, 65, 200):
        x = torch.randn(m, k, device="cuda")
        y_ref, y_nat = ref(x), nat(x)
        rel = ((y_nat - y_ref).norm() / y_ref.norm()).item()
        # GEMV (<= 8 tokens) and every fp32 path multiply in fp32. Only the
        # fp16/bf16 tensor-core path rounds x~ to the activation dtype.
        assert rel < (5e-6 if m <= 8 else 2e-5), (name, shape, m, rel)
    assert nat._native_state is not None and "ops" in nat._native_state


@pytest.mark.parametrize("rows", (0, 1, 9, 65))
def test_native_forward_with_grad_input_returns_detached_output(rows):
    _ops()
    n, k = 48, 80
    module = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=True)
    module.pack(torch.nn.Linear(k, n), fitq_result=_result("t3", n, k))
    module.cuda().eval()
    x = torch.randn(rows, k, device="cuda", requires_grad=True)

    out = module(x)
    assert out.grad_fn is None
    assert not out.requires_grad
    if rows:
        assert module._native_state is not None and "ops" in module._native_state
    with torch.no_grad():
        expected = module(x.detach())
    assert out.shape == (rows, n)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_native_prefill_preserves_rotated_output_range():
    _ops()
    k = n = 16
    result = _result("t3", n, k)
    code = codec.get_code(result.code)
    unit = codec.dequantize_rotated_rows(
        result.streams, code, result.unit, torch.ones_like(result.s_row), n, k, 0, n
    ).double()
    scales = torch.full((n,), 2.0**-14, dtype=torch.float16)
    scales[0] = 2.0**math.ceil(math.log2(10.0 / abs(unit[0, 0].item())))
    result = replace(result, s_row=scales)
    module = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=False)
    module.pack(torch.nn.Linear(k, n, bias=False), fitq_result=result)
    module.cuda().eval()
    x = (module.signs("in").float().unsqueeze(0).expand(65, -1) * 2048.0).half()
    # Aligned signs produce one rotated coefficient of 8192. The independent
    # packed decoder and Hadamard show why the final output still fits in FP16.
    rotated_output = unit[:, 0] * scales.double() * 8192.0
    assert rotated_output.abs().max().item() > torch.finfo(torch.float16).max
    hadamard = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(n)] for i in range(n)],
        dtype=torch.float64,
        device=x.device,
    ) / math.sqrt(n)
    expected = ((rotated_output.to(x.device) @ hadamard) * module.signs("out")).to(x.dtype)
    assert expected.isfinite().all()
    with torch.inference_mode():
        for rows in (64, 65):
            actual = module(x[:rows])
            assert actual.dtype == x.dtype
            torch.testing.assert_close(actual, expected.expand(rows, -1), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_native_matches_torch_activation_dtype(dtype):
    """Compute dtype follows the activation dtype; fp32 never falls back to bf16."""

    _ops()
    n, k = 2816, 1024
    res = _result("t3", n, k)
    lin = torch.nn.Linear(k, n, bias=True)
    ref = FITQLinear(bits=3, in_features=k, out_features=n, bias=True)
    nat = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=True)
    ref.pack(lin, fitq_result=res)
    nat.pack(lin, fitq_result=res)
    ref, nat = ref.cuda(), nat.cuda()
    limits = {torch.float32: 5e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}
    for m in (9, 32, 64, 65, 128, 512):
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        y_ref, y_nat = ref(x), nat(x)
        assert y_nat.dtype == dtype and y_ref.dtype == dtype
        rel = ((y_nat.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
        assert rel < limits[dtype], (dtype, m, rel)
    assert nat._native_state is not None and "ops" in nat._native_state


def test_native_uses_subnormal_fp16_checkpoint_scales():
    _ops()
    result = _result("t4", 32, 32)
    result.s_row.fill_(2.0**-20)
    source = torch.nn.Linear(32, 32, bias=False)
    reference = FITQLinear(bits=4, in_features=32, out_features=32)
    native = FITQCudaLinear(bits=4, in_features=32, out_features=32)
    for kernel in (reference, native):
        kernel.pack(source, fitq_result=result)
        kernel.cuda()
    x = torch.eye(32, device="cuda")[:5] * 2.0**15
    expected = x.double() @ reference.dequantize_weight().double().mT
    assert torch.count_nonzero(expected)
    torch.testing.assert_close(native(x).double(), expected, rtol=1e-5, atol=1e-7)
    assert native._native_state is not None and "ops" in native._native_state


@pytest.mark.parametrize("name", sorted(codec.CODES))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_native_mma_matches_torch(name, dtype):
    """The 9-64 token tensor-core path covers every code family and both dtypes."""

    _ops()
    n, k = 1024, 2048
    res = _result(name, n, k)
    lin = torch.nn.Linear(k, n, bias=True)
    ref = FITQLinear(bits=codec.get_code(name).bits, in_features=k, out_features=n, bias=True)
    nat = FITQCudaLinear(bits=codec.get_code(name).bits, in_features=k, out_features=n, bias=True)
    ref.pack(lin, fitq_result=res)
    nat.pack(lin, fitq_result=res)
    ref, nat = ref.cuda(), nat.cuda()
    limit = 2e-3 if dtype == torch.float16 else 1e-2
    for m in (9, 33, 64):
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        y_ref, y_nat = ref(x), nat(x)
        rel = ((y_nat.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
        assert rel < limit, (name, dtype, m, rel)
    assert nat._native_state is not None and "ops" in nat._native_state


@pytest.mark.parametrize("name", ("t2p5", "t3", "t3p5", "t4"))
def test_native_encoder_streams_decode_to_reported_values(name):
    _ops()
    code = codec.get_code(name)
    torch.manual_seed(0)
    x = torch.randn(64, 256, device="cuda")
    words, q = encode_tiles(codec.q_targets(x, code, code.default_unit), code, code.default_keep)
    assert torch.equal(codec.decode_rings(words.to(torch.int64), code, 256), q)
    assert bool(codec.check_pad_bits(code, words, 256).all())
    native = ((q.float() - code.centre) * code.default_unit - x).square().mean()
    _, q_ref = codec.encode_rings_reference(codec.q_targets(x[:16], code, code.default_unit), code)
    reference = ((q_ref.float() - code.centre) * code.default_unit - x[:16]).square().mean()
    assert native < 1.1 * reference


@pytest.mark.parametrize("shape", ((0, 80), (0, 3, 80)))
def test_native_empty_input(shape):
    """An empty batch must return an empty Linear output instead of crashing."""
    _ops()
    n, k = 48, 80
    res = _result("t3", n, k)
    lin = torch.nn.Linear(k, n, bias=True)
    nat = FITQCudaLinear(bits=codec.get_code("t3").bits, in_features=k, out_features=n, bias=True)
    nat.pack(lin, fitq_result=res)
    nat = nat.cuda()

    # A non-empty call first proves the module serves through the native kernel,
    # so the empty call below cannot pass by falling back to the Torch path.
    assert nat(torch.randn(1, k, device="cuda", dtype=torch.float16)).shape == (1, n)
    assert nat._native_state is not None

    x = torch.empty(shape, device="cuda", dtype=torch.float16)
    y = nat(x)
    assert y.shape == shape[:-1] + (n,)
    assert y.dtype == x.dtype
    assert y.device == x.device


@pytest.mark.parametrize("chunk", (512, 1024, 2048, 4096))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_native_rotation_blocks_match_torch(chunk, dtype):
    """Input rotation and output finish match Torch for every shared-memory block size."""

    ops = _ops()
    torch.manual_seed(0)
    m, k = 3, 2 * chunk
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    bits = torch.randint(-2**31, 2**31 - 1, (k // 32,), dtype=torch.int32, device="cuda")
    sign_bits = (bits.to(torch.int64).unsqueeze(1) >> torch.arange(32, device="cuda")) & 1
    signs = (1 - 2 * sign_bits).reshape(-1).float()

    xr, parts = ops.rotate_in(x, bits, chunk, True)
    expected_xr = codec.rotate(x.float(), signs, chunk)
    torch.testing.assert_close(xr, expected_xr, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        parts, expected_xr.reshape(m, -1, chunk).sum(-1), rtol=1e-5, atol=1e-4
    )

    partial = torch.randn(2, m, k, device="cuda")
    sum_parts = torch.randn(m, 1, device="cuda")
    s_row = torch.rand(k, device="cuda").mul_(0.1).add_(0.01).half()
    bias = torch.randn(k, device="cuda")
    out = ops.finish(partial, sum_parts, s_row, bits, bias, chunk, True, True, 0.25, 0.75, dtype)
    summed = (partial.sum(0) - 0.25 * sum_parts) * (0.75 * s_row.float())
    expected = (codec.hadamard_blocks(summed, chunk) * signs + bias).to(dtype)
    if dtype == torch.float32:
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)
    else:
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
