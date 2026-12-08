# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native FITQ kernels (CUDA SM80+, ROCm RDNA4) against the portable Torch module."""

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
    for m in (1, 5, 8, 9, 33, 200):
        x = torch.randn(m, k, device="cuda")
        y_ref, y_nat = ref(x), nat(x)
        rel = ((y_nat - y_ref).norm() / y_ref.norm()).item()
        # GEMV (<= 8 tokens) multiplies in fp32; the tensor-core path rounds x~ to bf16.
        assert rel < (5e-6 if m <= 8 else 1e-2), (name, shape, m, rel)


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
