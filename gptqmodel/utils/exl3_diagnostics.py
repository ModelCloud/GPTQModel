# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Hessian failure diagnostics and the EXL3 quantizer numerical contract."""

from __future__ import annotations

import json
import math
from typing import Any

import pcre
import torch

from ..exllamav3.modules.quant.exl3_lib.quantize import (
    EXL3_HESSIAN_NUMERICAL_CONTRACT,
    EXL3_HESSIAN_SYMMETRY_CONTRACT,
)
from .metal_linalg import cholesky_ex as _metal_cholesky_ex


EXL3_HESSIAN_CAPTURE_CONTRACT = "raw-xtx-sum-fp32-v1"
_CHOLESKY_MINOR_PATTERN = pcre.compile(r"leading minor of order (\d+)")


def _finite_scalar(value: torch.Tensor) -> float | None:
    scalar = float(value.item())
    return scalar if math.isfinite(scalar) else None


@torch.no_grad()
def _hessian_matrix_diagnostics(hessian: torch.Tensor) -> dict[str, Any]:
    """Collect bounded, non-mutating diagnostics for one Hessian matrix."""

    rows = int(hessian.shape[0]) if hessian.ndim == 2 else 0
    columns = int(hessian.shape[1]) if hessian.ndim == 2 else 0
    diagnostics: dict[str, Any] = {
        "shape": [rows, columns],
        "dtype": str(hessian.dtype),
        "nonfinite_count": 0,
        "symmetry_max_abs": 0.0,
        "diagonal_min": None,
        "diagonal_mean": None,
        "diagonal_max": None,
    }
    if not rows or rows != columns:
        return diagnostics

    chunk_rows = min(rows, 1024)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block = hessian[start:stop]
        diagnostics["nonfinite_count"] += int(
            (~torch.isfinite(block)).sum().item()
        )
        difference = block - hessian[:, start:stop].transpose(0, 1)
        block_max = _finite_scalar(difference.abs().max())
        if block_max is not None:
            diagnostics["symmetry_max_abs"] = max(
                diagnostics["symmetry_max_abs"],
                block_max,
            )

    diagonal = torch.diagonal(hessian)
    diagnostics.update(
        {
            "diagonal_min": _finite_scalar(diagonal.min()),
            "diagonal_mean": _finite_scalar(diagonal.mean()),
            "diagonal_max": _finite_scalar(diagonal.max()),
        }
    )
    return diagnostics


@torch.no_grad()
def _symmetrized_cholesky_diagnostics(hessian: torch.Tensor) -> dict[str, Any]:
    """Test the mathematically equivalent symmetric matrix after a failure."""

    rows = int(hessian.shape[0]) if hessian.ndim == 2 else 0
    columns = int(hessian.shape[1]) if hessian.ndim == 2 else 0
    diagnostics: dict[str, Any] = {
        "attempted": False,
        "succeeded": None,
        "leading_minor": None,
    }
    if not rows or rows != columns or not torch.isfinite(hessian).all():
        return diagnostics

    diagnostics["attempted"] = True
    try:
        symmetric = (hessian + hessian.transpose(0, 1)) * 0.5
        factor, info = _metal_cholesky_ex(symmetric, check_errors=False)
        info_value = int(info.item())
        diagnostics["succeeded"] = info_value == 0
        diagnostics["leading_minor"] = info_value or None
        del factor, symmetric
    except Exception as probe_error:
        diagnostics["error_type"] = type(probe_error).__name__
        diagnostics["error"] = str(probe_error)
    return diagnostics


@torch.no_grad()
def _exl3_quantization_failure_message(
    *,
    error: Exception,
    module_full_name: str,
    request_sha256: str | None,
    hessian: torch.Tensor,
    sample_count: int,
    sigma_reg: float,
    raw_hessian: torch.Tensor | None = None,
) -> str:
    """Create bounded diagnostics from EXL3's current Hessian on failure."""

    error_text = str(error)
    minor_match = _CHOLESKY_MINOR_PATTERN.search(error_text)
    current_diagnostics = _hessian_matrix_diagnostics(hessian)
    current_diagnostics.update(
        {
            # quantize_exl3 mutates the raw X^T X input during finalization. At
            # Cholesky time this is the regularized, Hadamard-transformed matrix.
            "state": "quantizer-owned-current-matrix",
            "sample_count": int(sample_count),
            "sigma_reg": float(sigma_reg),
            "symmetrized_cholesky": _symmetrized_cholesky_diagnostics(hessian),
        }
    )
    diagnostics = {
        "schema": "gptqmodel.exl3-quantization-failure",
        "schema_version": 1,
        "module_full_name": module_full_name,
        "request_sha256": request_sha256,
        "error_type": type(error).__name__,
        "error": error_text,
        "cholesky_leading_minor": (
            int(minor_match.group(1)) if minor_match is not None else None
        ),
        "hessian": current_diagnostics,
        "raw_hessian": (
            {
                **_hessian_matrix_diagnostics(raw_hessian),
                "state": "unmodified-raw-xtx-sum",
                "sample_count": int(sample_count),
            }
            if raw_hessian is not None
            else None
        ),
    }
    return "EXL3 quantization failed: " + json.dumps(
        diagnostics,
        sort_keys=True,
        separators=(",", ":"),
    )


def exl3_quantization_failure_message(
    *,
    error: Exception,
    module_full_name: str,
    request_sha256: str | None,
    hessian: torch.Tensor,
    sample_count: int,
    sigma_reg: float,
    raw_hessian: torch.Tensor | None = None,
) -> str:
    """Never let diagnostic collection mask the original quantizer failure."""

    try:
        return _exl3_quantization_failure_message(
            error=error,
            module_full_name=module_full_name,
            request_sha256=request_sha256,
            hessian=hessian,
            sample_count=sample_count,
            sigma_reg=sigma_reg,
            raw_hessian=raw_hessian,
        )
    except Exception as diagnostic_error:
        fallback = {
            "schema": "gptqmodel.exl3-quantization-failure",
            "schema_version": 1,
            "module_full_name": module_full_name,
            "request_sha256": request_sha256,
            "error_type": type(error).__name__,
            "error": str(error),
            "diagnostic_error_type": type(diagnostic_error).__name__,
            "diagnostic_error": str(diagnostic_error),
            "hessian": {
                "state": "diagnostic-collection-failed",
                "sample_count": int(sample_count),
                "sigma_reg": float(sigma_reg),
            },
        }
        return "EXL3 quantization failed: " + json.dumps(
            fallback,
            sort_keys=True,
            separators=(",", ":"),
        )


def validate_exl3_hessian_metrics(
    metrics: dict[str, Any],
    *,
    sample_count: int,
    sigma_reg: float,
    uncalibrated: bool = False,
) -> None:
    """Require the complete production Hessian numerical contract.

    A starved module is quantized by EXL3's uncalibrated ``fallback_quant``
    path (#4995). There is no Hessian solve, so the quantizer reports
    ``quantizer_path="fallback"`` and
    ``hessian_metric_status="not_applicable_fallback"`` with a zero sample
    count. Every other term of the numerical contract is still required, so a
    broken fallback run cannot pass as a calibrated one.

    A calibrated module may also report ``"regularized_fallback"``: the
    quantization itself is complete, but the undamped weight-space proxy
    cancelled, so the reported ratio is the regularized one
    (``reported_metric_kind="regularized_hessian_weighted_relative_error"``).
    ``"unreliable_trace"`` (a non-finite or negative trace) and any other
    status are rejected.
    """

    expected_sample_count = 0 if uncalibrated else sample_count
    diagonal_addend = metrics.get("hessian_regularization_diagonal_addend")
    symmetry_correction = metrics.get("hessian_symmetry_correction_max_abs")
    selected_global_scale = metrics.get("selected_global_scale")
    scale_search_mse = metrics.get("scale_search_mse")
    if (
        metrics.get("quantizer_path")
        != ("fallback" if uncalibrated else "hessian_ldlq")
        or metrics.get("hessian_metric_status")
        not in (
            ("not_applicable_fallback",)
            if uncalibrated
            else ("ok", "regularized_fallback")
        )
        or metrics.get("hessian_sample_count") != expected_sample_count
        or metrics.get("hessian_regularization_sigma") != sigma_reg
        or metrics.get("hessian_numerical_contract")
        != EXL3_HESSIAN_NUMERICAL_CONTRACT
        or metrics.get("hessian_transform_compute_dtype") != "torch.float64"
        or metrics.get("hessian_storage_dtype") != "torch.float32"
        or metrics.get("hessian_regularization_placement")
        != "before-fp64-congruence"
        or metrics.get("hessian_symmetry_restoration")
        != EXL3_HESSIAN_SYMMETRY_CONTRACT
        or isinstance(diagonal_addend, bool)
        or not isinstance(diagonal_addend, (int, float))
        or not math.isfinite(diagonal_addend)
        or diagonal_addend <= 0.0
        or isinstance(symmetry_correction, bool)
        or not isinstance(symmetry_correction, (int, float))
        or not math.isfinite(symmetry_correction)
        or symmetry_correction < 0.0
        or isinstance(selected_global_scale, bool)
        or not isinstance(selected_global_scale, (int, float))
        or not math.isfinite(selected_global_scale)
        or selected_global_scale <= 0.0
        or isinstance(scale_search_mse, bool)
        or not isinstance(scale_search_mse, (int, float))
        or not math.isfinite(scale_search_mse)
        or scale_search_mse < 0.0
    ):
        observed = {
            key: metrics.get(key)
            for key in (
                "quantizer_path",
                "hessian_metric_status",
                "hessian_sample_count",
                "hessian_regularization_sigma",
                "hessian_numerical_contract",
                "hessian_transform_compute_dtype",
                "hessian_storage_dtype",
                "hessian_regularization_placement",
                "hessian_regularization_diagonal_addend",
                "hessian_symmetry_restoration",
                "hessian_symmetry_correction_max_abs",
                "selected_global_scale",
                "scale_search_mse",
            )
        }
        raise RuntimeError(
            "EXL3 quantizer returned an invalid Hessian numerical contract: "
            f"expected_sample_count={expected_sample_count}, "
            f"expected_sigma_reg={sigma_reg}, observed={observed!r}"
        )


__all__ = [
    "EXL3_HESSIAN_CAPTURE_CONTRACT",
    "exl3_quantization_failure_message",
    "validate_exl3_hessian_metrics",
]
