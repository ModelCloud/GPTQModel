# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF57 residue conversion does not need cuBLAS 13.4 or an Ada GPU."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA",
)


def test_residue_integer_oracle():
    import math
    import random

    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx import _nf57_residues as crt

    rng = random.Random(4059)
    integers = [0, 1, -1, (1 << 180) - 1, 1 - (1 << 180)]
    integers += [rng.randrange(-(1 << 179), 1 << 179) for _ in range(128-len(integers))]
    residues = torch.tensor([[(s % p) - 512*p for s in integers] for p in crt._PRIMES],
                            dtype=torch.int32, device="cuda")
    result = torch.empty(128, dtype=torch.float64, device="cuda")
    _, encode, merge = crt._kernels(result.device)
    stream = torch.cuda.current_stream().cuda_stream
    crt._merge(merge, stream, residues, result.view(1, 128), 0, 128)
    expected = [math.ldexp(float(s), -160) for s in integers]
    assert all(abs(a-b) <= math.ulp(b) for a, b in zip(result.tolist(), expected))

    samples = [0., -0., 2.0**-28, -2.0**-28, math.nextafter(16., 0.), -math.nextafter(16., 0.)]
    samples += [math.ldexp(rng.uniform(-1, 1), rng.randint(-18, 3)) for _ in range(128-len(samples))]
    operands = torch.tensor(samples, dtype=torch.float64, device="cuda")
    encoded = torch.empty((25, 128), dtype=torch.int8, device="cuda")
    invalid = torch.zeros(1, dtype=torch.int32, device="cuda")
    crt._encode(encode, stream, operands, encoded, invalid)
    assert invalid.item() == 0
    for p, observed in zip(crt._PRIMES, encoded.tolist()):
        residues = [int(math.ldexp(v, 80)) % p for v in samples]
        assert observed == [r - p if r > p//2 else r for r in residues]

    for bad in (16.0, math.nextafter(2.0**-28, 0.0), math.inf, math.nan):
        operands[9] = bad
        invalid.zero_()
        crt._encode(encode, stream, operands, encoded, invalid)
        assert invalid.item() == 1


def test_signed_digit_panels():
    from types import SimpleNamespace

    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx._nf57_digits import accumulate

    def decode(packed, escapes, exp_base, width, k):
        return packed.view(torch.int64)

    def panel_mm(a, b):
        # Small exact integer sums, independent of the Ada cuBLASLt plan.
        return (a.double() @ b.double().t()).int()

    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(64, 256, dtype=torch.float64, device="cuda")
        w = torch.randn(128, 256, dtype=x.dtype, device=x.device)
        x[0].zero_()
        x[0, :3] = x.new_tensor([8, 2**-28, 8])
        w[0, :3] = x.new_tensor([8, 2**-28, -8])
        layer = SimpleNamespace(out_features=128, packed=w, escapes=None, exp_base=0)
        out = x.new_empty((64, 128))
        invalid = x.new_zeros(1, dtype=torch.int32)
        assert accumulate(layer, x, out, invalid, 64, decode, panel_mm)
        assert invalid.item() == 0
        assert out[0, 0].item() == 2**-56
        torch.testing.assert_close(out, x @ w.t(), atol=2e-12, rtol=2e-12)
        w[-1, -1] = 16
        assert accumulate(layer, x, out, invalid, 64, decode, panel_mm)
        assert invalid.item() == 1
