# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPTC Hessian-weighted (block LDLQ) encoding on the unchanged row-major layout."""

import pytest
import torch

from gptqmodel.quantization.cptc import CPTCSpec, decode_weight, quantize_weight


SPEC = CPTCSpec(bits=3, trellis_depth=8, table_q=6, block_size=128)


def _weight(rows=16, columns=384, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((rows, columns), generator=generator) * 0.02


def _low_rank_hessian(columns, rank=6, strength=50.0, seed=1):
    generator = torch.Generator().manual_seed(seed)
    basis = torch.randn((columns, rank), generator=generator)
    gram = basis @ basis.T
    return torch.eye(columns) + strength * gram / torch.linalg.eigvalsh(gram)[-1]


def _proxy_error(weight, decoded, hessian):
    delta = weight - decoded
    return float(torch.einsum("ij,jk,ik->", delta, hessian, delta) / torch.einsum("ij,jk,ik->", weight, hessian, weight))


@pytest.mark.parametrize("codebook_format", ("fitted_bf16", "e2m5"))
def test_identity_hessian_matches_plain_encode(codebook_format):
    # chol(I^-1) has no off-diagonal feedback, so the column-ordered path must
    # reproduce the plain row-batched encode bit for bit.
    weight = _weight()
    device = torch.device("cpu")
    plain = quantize_weight(weight, SPEC, device=device, codebook_format=codebook_format)
    weighted = quantize_weight(
        weight, SPEC, device=device, codebook_format=codebook_format, hessian=torch.eye(weight.shape[1]),
    )
    for expected, actual in zip(plain, weighted):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(expected, actual)


@pytest.mark.parametrize("codebook_format", ("fitted_bf16", "e2m5"))
def test_correlated_hessian_lowers_proxy_error(codebook_format):
    weight = _weight(rows=32)
    hessian = _low_rank_hessian(weight.shape[1])
    device = torch.device("cpu")
    errors = {}
    for name, h in (("plain", None), ("weighted", hessian)):
        packed, table, coeffs, scales = quantize_weight(
            weight, SPEC, device=device, codebook_format=codebook_format, hessian=h,
        )
        assert packed.shape == (weight.shape[0], weight.shape[1] // SPEC.block_size, SPEC.block_bytes)
        decoded = decode_weight(packed, table, coeffs, scales, SPEC, weight.shape[1])
        assert bool(torch.isfinite(decoded).all())
        errors[name] = _proxy_error(weight, decoded, hessian)
    assert errors["weighted"] < 0.9 * errors["plain"]


def test_hessian_encode_rejects_unsupported_inputs():
    weight = _weight()
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="fitted_bf16"):
        quantize_weight(weight, SPEC, device=device, codebook_format="instream_log8", hessian=torch.eye(384))
    with pytest.raises(ValueError, match=r"\[384, 384\]"):
        quantize_weight(weight, SPEC, device=device, codebook_format="fitted_bf16", hessian=torch.eye(128))
    with pytest.raises(ValueError, match="divisible by block_size"):
        quantize_weight(weight[:, :200], SPEC, device=device, codebook_format="fitted_bf16", hessian=torch.eye(200))
