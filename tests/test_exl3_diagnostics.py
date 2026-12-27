# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

import gptqmodel.utils.exl3_diagnostics as exl3_diagnostics
from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import (
    EXL3_HESSIAN_NUMERICAL_CONTRACT,
    EXL3_HESSIAN_SYMMETRY_CONTRACT,
)
from gptqmodel.utils.exl3_diagnostics import (
    exl3_quantization_failure_message,
    validate_exl3_hessian_metrics,
)


def test_quantization_failure_message_identifies_hessian_and_minor() -> None:
    hessian = torch.tensor([[2.0, 0.5], [0.5, -1.0]], dtype=torch.float32)
    message = exl3_quantization_failure_message(
        error=RuntimeError(
            "linalg.cholesky: the leading minor of order 2 is not positive-definite"
        ),
        module_full_name="model.layers.0.mlp.experts.29.down_proj",
        request_sha256="a" * 64,
        hessian=hessian,
        sample_count=1024,
        sigma_reg=0.025,
        raw_hessian=torch.eye(2, dtype=torch.float32) * 4.0,
    )

    diagnostics = json.loads(message.removeprefix("EXL3 quantization failed: "))
    assert diagnostics["module_full_name"].endswith("experts.29.down_proj")
    assert diagnostics["request_sha256"] == "a" * 64
    assert diagnostics["cholesky_leading_minor"] == 2
    assert diagnostics["hessian"] == {
        "state": "quantizer-owned-current-matrix",
        "shape": [2, 2],
        "dtype": "torch.float32",
        "sample_count": 1024,
        "sigma_reg": 0.025,
        "nonfinite_count": 0,
        "symmetry_max_abs": 0.0,
        "diagonal_min": -1.0,
        "diagonal_mean": 0.5,
        "diagonal_max": 2.0,
        "symmetrized_cholesky": {
            "attempted": True,
            "succeeded": False,
            "leading_minor": 2,
        },
    }
    assert diagnostics["raw_hessian"] == {
        "state": "unmodified-raw-xtx-sum",
        "shape": [2, 2],
        "dtype": "torch.float32",
        "sample_count": 1024,
        "nonfinite_count": 0,
        "symmetry_max_abs": 0.0,
        "diagonal_min": 4.0,
        "diagonal_mean": 4.0,
        "diagonal_max": 4.0,
    }


def test_quantization_failure_message_preserves_error_when_diagnostics_fail(
    monkeypatch,
) -> None:
    def fail_diagnostics(**_kwargs):
        raise KeyError("diagnostic-field")

    monkeypatch.setattr(
        exl3_diagnostics,
        "_exl3_quantization_failure_message",
        fail_diagnostics,
    )
    message = exl3_quantization_failure_message(
        error=RuntimeError("original cholesky failure"),
        module_full_name="model.layers.0.mlp.experts.29.down_proj",
        request_sha256="b" * 64,
        hessian=torch.eye(2),
        sample_count=1024,
        sigma_reg=0.025,
    )
    diagnostics = json.loads(message.removeprefix("EXL3 quantization failed: "))
    assert diagnostics["error"] == "original cholesky failure"
    assert diagnostics["diagnostic_error_type"] == "KeyError"
    assert diagnostics["hessian"]["state"] == "diagnostic-collection-failed"


def test_hessian_metrics_bind_fp64_congruence_contract() -> None:
    metrics = {
        "quantizer_path": "hessian_ldlq",
        "hessian_metric_status": "ok",
        "hessian_sample_count": 2821,
        "hessian_regularization_sigma": 0.025,
        "hessian_numerical_contract": EXL3_HESSIAN_NUMERICAL_CONTRACT,
        "hessian_transform_compute_dtype": "torch.float64",
        "hessian_storage_dtype": "torch.float32",
        "hessian_regularization_placement": "before-fp64-congruence",
        "hessian_regularization_diagonal_addend": 0.000180678,
        "hessian_symmetry_restoration": EXL3_HESSIAN_SYMMETRY_CONTRACT,
        "hessian_symmetry_correction_max_abs": 1e-12,
        "selected_global_scale": 0.9926824431197947,
        "scale_search_mse": 0.10599474608898163,
    }
    validate_exl3_hessian_metrics(
        metrics,
        sample_count=2821,
        sigma_reg=0.025,
    )

    metrics["hessian_numerical_contract"] = "legacy-fp32"
    with pytest.raises(RuntimeError, match="numerical contract"):
        validate_exl3_hessian_metrics(
            metrics,
            sample_count=2821,
            sigma_reg=0.025,
        )


@pytest.mark.parametrize(
    ("status", "accepted"),
    [
        ("ok", True),
        ("regularized_fallback", True),
        ("unreliable_trace", False),
        ("out_of_memory", False),
        ("not_applicable_fallback", False),
    ],
)
def test_hessian_metrics_status_for_calibrated_modules(status: str, accepted: bool) -> None:
    metrics = {
        "quantizer_path": "hessian_ldlq",
        "hessian_metric_status": status,
        "hessian_sample_count": 2821,
        "hessian_regularization_sigma": 0.025,
        "hessian_numerical_contract": EXL3_HESSIAN_NUMERICAL_CONTRACT,
        "hessian_transform_compute_dtype": "torch.float64",
        "hessian_storage_dtype": "torch.float32",
        "hessian_regularization_placement": "before-fp64-congruence",
        "hessian_regularization_diagonal_addend": 0.000180678,
        "hessian_symmetry_restoration": EXL3_HESSIAN_SYMMETRY_CONTRACT,
        "hessian_symmetry_correction_max_abs": 1e-12,
        "selected_global_scale": 0.9926824431197947,
        "scale_search_mse": 0.10599474608898163,
    }
    if accepted:
        validate_exl3_hessian_metrics(metrics, sample_count=2821, sigma_reg=0.025)
    else:
        with pytest.raises(RuntimeError, match="numerical contract"):
            validate_exl3_hessian_metrics(metrics, sample_count=2821, sigma_reg=0.025)


@pytest.mark.parametrize("invalid_mse", [-1.0, float("nan"), float("inf")])
def test_hessian_metrics_reject_invalid_scale_search_mse(invalid_mse: float) -> None:
    metrics = {
        "quantizer_path": "hessian_ldlq",
        "hessian_metric_status": "ok",
        "hessian_sample_count": 2821,
        "hessian_regularization_sigma": 0.025,
        "hessian_numerical_contract": EXL3_HESSIAN_NUMERICAL_CONTRACT,
        "hessian_transform_compute_dtype": "torch.float64",
        "hessian_storage_dtype": "torch.float32",
        "hessian_regularization_placement": "before-fp64-congruence",
        "hessian_regularization_diagonal_addend": 0.000180678,
        "hessian_symmetry_restoration": EXL3_HESSIAN_SYMMETRY_CONTRACT,
        "hessian_symmetry_correction_max_abs": 1e-12,
        "selected_global_scale": 0.9926824431197947,
        "scale_search_mse": invalid_mse,
    }

    with pytest.raises(RuntimeError, match="numerical contract"):
        validate_exl3_hessian_metrics(
            metrics,
            sample_count=2821,
            sigma_reg=0.025,
        )
