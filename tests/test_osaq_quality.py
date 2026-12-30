# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Small paired synthetic OSAQ quality check from the specification.

This is deliberately not a model or checkpoint test.  It follows the spec's
synthetic experiment (PCG64 seeds 17, 18, 19; W[32,128]; Xcal/Xtest[4096,128]
with the final 16 columns scaled by 0.01; W's last entry set to 8; everything
cast through FP16 and widened) and compares RTN with OSAQ+RTN on a held-out
set.  A same-distribution, unscaled held-out copy is retained only as a drift
control and is reported, not used to tune anything.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_osaq_codec_oracle import (
    decode_w4a16,
    encode_w4a16,
    serialize_w4a16,
)

from gptqmodel.quantization.osaq import osaq_preprocess


SEEDS = (17, 18, 19)
ROWS, COLUMNS = 32, 128
CALIBRATION_TOKENS = 4096
GROUP_SIZE = 128
GAMMA = 1e-4
TEMPERATURE = 0.1
MU1 = 1e-3
MU2 = 1e-3


def _canonicalize_rows(basis: np.ndarray) -> np.ndarray:
    out = np.array(basis, dtype=np.float64, copy=True)
    for row in out:
        anchor = int(np.argmax(np.abs(row)))
        if row[anchor] < 0.0:
            row *= -1.0
    return out


def _numpy_osaq_oracle(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    gamma: float,
    temperature: float,
    mu1: float,
    mu2: float,
) -> tuple[np.ndarray, int]:
    h = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    absolute = np.abs(eigenvalues)
    order = np.argsort(absolute, kind="stable")
    sorted_abs = absolute[order]
    total = float(np.sum(sorted_abs))
    threshold = gamma * total
    cumulative = 0.0
    k = 0
    for value in sorted_abs:
        k += 1
        cumulative += float(value)
        if cumulative >= threshold:
            break
    tolerance = 1e-12 * max(float(sorted_abs[-1]), 1e-300)
    boundary = float(sorted_abs[k - 1])
    while k < len(sorted_abs) and abs(float(sorted_abs[k]) - boundary) <= tolerance:
        k += 1
    basis = _canonicalize_rows(eigenvectors[:, order[:k]].T)
    v = basis.sum(axis=1)
    vv = np.outer(v, v)

    w = np.asarray(weight, dtype=np.float64)
    absolute_w = np.abs(w)
    row_max = absolute_w.max(axis=1, keepdims=True)
    logits = (absolute_w - row_max) / float(temperature)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    coefficients = np.empty((w.shape[0], k), dtype=np.float64)
    for row in range(w.shape[0]):
        s = probabilities[row]
        matrix = (basis * s[None, :]) @ basis.T + float(mu1) * np.eye(k)
        if mu2:
            matrix = matrix + float(mu2) * vv
        rhs = basis @ (s * w[row])
        coefficients[row] = np.linalg.solve(matrix, -rhs)
    return w + coefficients @ basis, k


def _quantize(weight: np.ndarray) -> tuple[np.ndarray, object]:
    encoded = encode_w4a16(weight, group_size=GROUP_SIZE)
    return decode_w4a16(encoded), encoded


def _direct_error(features: np.ndarray, source: np.ndarray, decoded: np.ndarray) -> float:
    difference = decoded - source
    numerator = float(np.sum((features @ difference.T) ** 2))
    denominator = float(np.sum((features @ source.T) ** 2))
    return numerator / denominator


@pytest.mark.slow
def test_synthetic_heldout_median_improves_with_osaq_plus_rtn():
    deltas: list[float] = []
    reports: list[str] = []

    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed))
        weight = rng.standard_normal((ROWS, COLUMNS))
        calibration = rng.standard_normal((CALIBRATION_TOKENS, COLUMNS))
        heldout = rng.standard_normal((CALIBRATION_TOKENS, COLUMNS))
        drift_heldout = heldout.copy()  # original-variance drift control

        calibration[:, -16:] *= 0.01
        heldout[:, -16:] *= 0.01
        weight[:, -1] = 8.0

        weight16 = weight.astype(np.float16).astype(np.float64)
        calibration16 = calibration.astype(np.float16).astype(np.float64)
        heldout16 = heldout.astype(np.float16).astype(np.float64)
        drift16 = drift_heldout.astype(np.float16).astype(np.float64)

        hessian = (calibration16.T @ calibration16) / CALIBRATION_TOKENS

        torch_result = osaq_preprocess(
            torch.from_numpy(weight16),
            torch.from_numpy(hessian),
            gamma=GAMMA,
            temperature=TEMPERATURE,
            mu1=MU1,
            mu2=MU2,
            work_dtype=torch.float64,
            return_aux=True,
        )
        osaq_weight = torch_result.weight.detach().cpu().numpy().astype(np.float64)
        oracle_weight, oracle_k = _numpy_osaq_oracle(
            weight16,
            hessian,
            gamma=GAMMA,
            temperature=TEMPERATURE,
            mu1=MU1,
            mu2=MU2,
        )
        assert torch_result.k == oracle_k
        relative_oracle_error = float(
            np.linalg.norm(osaq_weight - oracle_weight) / max(np.linalg.norm(oracle_weight), 1e-30)
        )
        assert relative_oracle_error <= 1e-10

        rtn_decoded, rtn_encoded = _quantize(weight16)
        osaq_decoded, osaq_encoded = _quantize(osaq_weight)
        assert len(serialize_w4a16(rtn_encoded)) == len(serialize_w4a16(osaq_encoded))

        calibration_rtn = _direct_error(calibration16, weight16, rtn_decoded)
        calibration_osaq = _direct_error(calibration16, weight16, osaq_decoded)
        heldout_rtn = _direct_error(heldout16, weight16, rtn_decoded)
        heldout_osaq = _direct_error(heldout16, weight16, osaq_decoded)
        delta = heldout_osaq - heldout_rtn
        deltas.append(delta)

        drift_rtn = _direct_error(drift16, weight16, rtn_decoded)
        drift_osaq = _direct_error(drift16, weight16, osaq_decoded)
        weight_mse_rtn = float(np.mean((rtn_decoded - weight16) ** 2))
        weight_mse_osaq = float(np.mean((osaq_decoded - weight16) ** 2))
        correction_energy = float(np.sum((osaq_weight - weight16) ** 2))
        row_range = float(np.max(np.ptp(weight16, axis=1)))
        reports.append(
            f"seed={seed} k={torch_result.k} "
            f"cal_rtn={calibration_rtn:.9f} cal_osaq={calibration_osaq:.9f} "
            f"held_rtn={heldout_rtn:.9f} held_osaq={heldout_osaq:.9f} "
            f"delta={delta:+.9f} drift_delta={drift_osaq - drift_rtn:+.9f} "
            f"weight_mse_rtn={weight_mse_rtn:.9f} "
            f"weight_mse_osaq={weight_mse_osaq:.9f} "
            f"correction_energy={correction_energy:.9f} "
            f"row_range={row_range:.9f} oracle_rel={relative_oracle_error:.3e}"
        )

    print("\n".join(reports))
    median_delta = float(np.median(np.asarray(deltas, dtype=np.float64)))
    print(f"median held-out delta (OSAQ+RTN - RTN) = {median_delta:+.9f}")
    assert median_delta < 0.0
