# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import finalize_capture_H
from gptqmodel.quantization.config import FITQConfig, TetraConfig, VPTQConfig
from gptqmodel.quantization.fitq import FITQ, hessian_error
from gptqmodel.quantization.macaq import Macaq
from gptqmodel.quantization.mlx_exl3_pipeline import _reconstruction_error
from gptqmodel.quantization.nvfp4 import dequantize_nvfp4, gptq_nvfp4_quantize
from gptqmodel.quantization.tetra import Tetra
from gptqmodel.quantization.vptq import VPTQ
from gptqmodel.utils.tt_blockfloat_quant import gptq_solve_blockfloat


@pytest.mark.parametrize("method", ["fitq", "tetra", "vptq", "tt-in", "tt-out"])
def test_partly_dead_capture_is_invariant_to_activation_units(method):
    rng = torch.Generator().manual_seed(12)
    weight = torch.randn(32, 64, generator=rng)
    inputs = torch.randn(32, 64, generator=rng)
    inputs[:, ::2] = 0
    gram = inputs.double().T @ inputs.double()
    layer = torch.nn.Linear(64, 32, bias=False)
    if method == "fitq":
        task = FITQ(layer, FITQConfig(keep=16), bits=3)
    elif method == "tetra":
        task = Tetra(layer, TetraConfig(search_effort="fast"))
    elif method == "vptq":
        cfg = VPTQConfig(vector_lens=[-1, 4], num_centroids=[-1, 8], num_res_centroids=[-1, -1], kmeans_iters=12)
        task = VPTQ(layer, cfg)

    def solve(h):
        if method.startswith("tt-"):
            return gptq_solve_blockfloat(weight, h, bits=4, block_axis=method[3:])
        task.fallback = None
        return task.quantize_weight(weight, h)[0].quantized_weight

    torch.testing.assert_close(solve(gram), solve(gram * 2**-24), rtol=0, atol=0)


def test_nvfp4_dead_outlier_keeps_packed_live_channels():
    inputs = torch.eye(32)
    inputs[:, 0] = 0
    gram = inputs.T @ inputs
    weight = torch.randn(16, 32, generator=torch.Generator().manual_seed(17))
    outputs = []
    for value in (0, 1024):
        weight[:, 0] = value
        result = gptq_nvfp4_quantize(weight, gram)
        decoded = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
        outputs.append(inputs @ decoded.T)
    torch.testing.assert_close(*outputs, rtol=0, atol=0)


def test_fitq_small_reference_total_loss():
    ones = torch.ones(1, 1)
    assert hessian_error(ones, ones * 1e-36, ones) == pytest.approx(1)


def test_macaq_indefinite_capture_reports_unreliable_error():
    token = torch.randn(2, generator=torch.Generator().manual_seed(0))
    weight = torch.tensor([[1.0, 0.0]])
    reconstructed = weight + torch.tensor([[token[1], -token[0]]])
    assert math.isinf(
        Macaq.hessian_weighted_error(weight_original=weight, dequantized=reconstructed, hessian=token.outer(token))
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EXL3 factorization requires CUDA")
def test_reused_capture_with_changed_damping_matches_fresh():
    rng = torch.Generator(device="cuda").manual_seed(12)
    x = torch.randn(240, 128, device="cuda", generator=rng)
    h = x.T @ x
    scales = torch.ones(128, 1, device="cuda")

    def capture():
        return {"H": h.clone(), "count": len(x), "finalized": False}

    def finalize(state, sigma):
        args = {"sigma_reg": sigma}
        _, _, factor, _, diag = finalize_capture_H(state, args, False, su_scale=scales)
        return factor, diag, args["hessian_regularization_diagonal_addend"]

    state = capture()
    finalize(state, 0.01)
    torch.testing.assert_close(finalize(state, 0.25), finalize(capture(), 0.25))


def test_fitq_near_nullspace_error_matches_direct_projection():
    gen = torch.Generator().manual_seed(1)
    token = torch.randint(1, 200, (64,), generator=gen).float()
    error = torch.randn(1, 64, generator=gen)
    error[0, -1] = -(error[0, :-1].double() @ token[:-1].double()) / token[-1]
    reference = torch.ones_like(error)
    direct = ((error.double() @ token.double()) / token.double().sum()).square().item()
    assert hessian_error(error, token.outer(token), reference) == pytest.approx(direct, abs=1e-17)


def test_mlx_original_frame_score_matches_direct_outputs():
    rng = torch.Generator().manual_seed(217)
    x = torch.randn(12, 6, generator=rng).double() * 1e-10
    w = torch.randn(6, 7, generator=rng).double()
    q = w.clone()
    q[:, 4] *= 0.1
    direct = ((x @ (w - q)).square().sum() / (x @ w).square().sum()).item()
    assert _reconstruction_error(w.numpy(), q.numpy(), (x.T @ x).numpy(), chunk_columns=2) == pytest.approx(direct)
    with pytest.raises(ValueError, match="reference energy"):
        _reconstruction_error(w.numpy(), q.numpy(), torch.zeros(6, 6).numpy())


def test_fitq_candidate_score_uses_observed_channels():
    rng = torch.Generator().manual_seed(17)
    weight = torch.randn(32, 64, generator=rng)
    x = torch.randn(80, 64, generator=rng).double()
    x[:, ::2] = 0
    layer = torch.nn.Linear(64, 32, bias=False)
    task = FITQ(layer, FITQConfig(keep=16), bits=3)
    task.fallback = None
    result, _ = task.quantize_weight(weight, x.T @ x)
    delta = weight.double() - result.quantized_weight.double()
    expected = ((x @ delta.T).square().sum() / (x @ weight.double().T).square().sum()).item()
    assert result.stats["hessian_relative_error"] == pytest.approx(expected, rel=1e-5)
