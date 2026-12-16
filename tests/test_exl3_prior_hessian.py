"""Data-free proxy input Hessians reach EXL3's block-LDLQ path (not the uncalibrated fallback)."""

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import prior_hessian_data


def test_prior_hessian_data_is_private_single_use_capture():
    H = torch.eye(256) + 0.5 * torch.ones(256, 256) / 256
    data = prior_hessian_data(H)
    assert data["count"] == 1 and data["single_use"] and not data["finalized"]
    assert data["source"] == "prior"
    assert data["H"].dtype == torch.float32
    assert torch.equal(data["H"], H)
    assert data["H"].data_ptr() != H.data_ptr()  # EXL3 mutates H in place


@pytest.mark.parametrize(
    "H",
    [
        torch.ones(4, 5),
        torch.full((4, 4), float("nan")),
        torch.triu(torch.ones(4, 4)),
        -torch.eye(4),
    ],
)
def test_prior_hessian_data_rejects_invalid(H):
    with pytest.raises(ValueError):
        prior_hessian_data(H)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EXL3 encoder needs CUDA")
def test_prior_hessian_uses_ldlq_and_lowers_weighted_error():
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    torch.manual_seed(0)
    dev = torch.device("cuda:0")
    k, n = 256, 256
    w = torch.randn(k, n, device=dev)
    # Strongly anisotropic proxy input covariance (low-rank + floor).
    A = torch.randn(k, 8, device=dev)
    H = torch.eye(k, device=dev) + 50.0 * (A @ A.T) / torch.linalg.eigvalsh(A @ A.T)[-1]

    def run(h_data):
        args = {"K": 3, "devices": [dev], "apply_out_scales": None, "sigma_reg": 0.025, "seed": 787, "mcg": True}
        wq, _, _ = quantize_exl3(w.clone(), h_data, args, return_weight_q=True)
        e = wq - w
        return args["error_metrics"], (torch.trace(e.T @ H @ e) / torch.trace(w.T @ H @ w)).item()

    fb_metrics, fb_err = run({"H": torch.eye(k, device=dev), "count": 0, "single_use": True, "finalized": False})
    pr_metrics, pr_err = run(prior_hessian_data(H))
    assert fb_metrics["quantizer_path"] == "fallback"
    assert pr_metrics["quantizer_path"] == "hessian_ldlq"
    assert pr_metrics["hessian_source"] == "prior"
    assert pr_err < fb_err
