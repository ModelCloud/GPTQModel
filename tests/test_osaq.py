# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent FP64 oracle and boundary tests for OSAQ preprocessing."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import GPTQConfig, OSAQConfig, QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.osaq import osaq_preprocess


def _np64(tensor: torch.Tensor) -> np.ndarray:
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)


def _oracle_selection(hessian: np.ndarray, gamma: float) -> tuple[np.ndarray, int, float, float]:
    h = np.asarray(hessian, dtype=np.float64)
    h = 0.5 * (h + h.T)
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    abs_values = np.abs(eigenvalues)
    order = np.argsort(abs_values, kind="stable")
    sorted_abs = abs_values[order]
    total = float(sorted_abs.sum())
    if total == 0.0:
        return np.zeros((0, h.shape[0]), dtype=np.float64), 0, 0.0, 0.0
    threshold = float(gamma) * total
    cumulative = np.cumsum(sorted_abs)
    index = int(np.searchsorted(cumulative, threshold, side="left"))
    k = min(index + 1, len(sorted_abs))
    tolerance = 1e-12 * max(1.0, float(sorted_abs[-1]))
    boundary = sorted_abs[k - 1]
    while k < len(sorted_abs) and abs(sorted_abs[k] - boundary) <= tolerance:
        k += 1
    basis = eigenvectors[:, order[:k]].T
    # Canonicalize each eigenvector sign the same way as the implementation
    # so coefficient comparisons are not exposed to arbitrary eigensolver sign.
    for row in range(basis.shape[0]):
        anchor = int(np.argmax(np.abs(basis[row])))
        if basis[row, anchor] < 0.0:
            basis[row] *= -1.0
    selected = float(sorted_abs[:k].sum())
    return basis, k, selected, total


def _oracle_osaq(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    gamma: float,
    temperature: float,
    mu1: float,
    mu2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    w = np.asarray(weight, dtype=np.float64)
    basis, k, _, _ = _oracle_selection(hessian, gamma)
    if k == 0:
        return w.copy(), np.zeros((w.shape[0], 0)), basis, 0
    absolute = np.abs(w)
    row_max = absolute.max(axis=1, keepdims=True)
    logits = (absolute - row_max) / float(temperature)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    v = basis.sum(axis=1)
    coefficients = np.empty((w.shape[0], k), dtype=np.float64)
    identity = np.eye(k, dtype=np.float64)
    vv = np.outer(v, v)
    for row in range(w.shape[0]):
        s = probabilities[row]
        matrix = (basis * s[None, :]) @ basis.T + float(mu1) * identity + float(mu2) * vv
        rhs = basis @ (s * w[row])
        coefficients[row] = np.linalg.solve(matrix, -rhs)
    corrected = w + coefficients @ basis
    return corrected, coefficients, basis, k


def _oracle_objective(
    weight: np.ndarray,
    coefficients: np.ndarray,
    basis: np.ndarray,
    *,
    temperature: float,
    mu1: float,
    mu2: float,
) -> float:
    w = np.asarray(weight, dtype=np.float64)
    absolute = np.abs(w)
    row_max = absolute.max(axis=1, keepdims=True)
    logits = (absolute - row_max) / float(temperature)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    if coefficients.shape[1] == 0:
        return 0.0
    v = basis.sum(axis=1)
    delta = coefficients @ basis
    data_term = 0.5 * np.sum(probabilities * (w + delta) ** 2)
    l2_term = 0.5 * float(mu1) * np.sum(coefficients ** 2)
    shift_term = 0.5 * float(mu2) * np.sum((coefficients @ v) ** 2)
    return float(data_term + l2_term + shift_term)


def test_osaq_hand_example_diag_hessian_preserves_output_and_solution():
    weight = torch.tensor([[1.0, 8.0]], dtype=torch.float64)
    hessian = torch.diag(torch.tensor([10.0, 0.5], dtype=torch.float64))
    gamma, temperature, mu1, mu2 = 0.01, 0.1, 1e-3, 1e-3

    result = osaq_preprocess(
        weight,
        hessian,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        return_aux=True,
    )

    assert result.k == 1
    assert result.skipped is False
    assert result.coefficients.shape == (1, 1)
    assert result.basis.shape == (1, 2)
    s = torch.softmax(torch.abs(weight) / temperature, dim=-1)
    expected_b = -8.0 * s[0, 1] / (s[0, 1] + mu1 + mu2)
    delta = result.weight - weight
    assert delta[0, 0].item() == pytest.approx(0.0, abs=1e-12)
    assert delta[0, 1].item() == pytest.approx(expected_b.item(), abs=1e-10)
    assert result.coefficients[0, 0].item() == pytest.approx(expected_b.item(), abs=1e-10)

    x = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert torch.allclose(x @ result.weight.T, x @ weight.T, atol=1e-10, rtol=0)
    before = _oracle_objective(
        weight.numpy(),
        torch.zeros((1, 1), dtype=torch.float64).numpy(),
        result.basis.numpy(),
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    after = _oracle_objective(
        weight.numpy(),
        result.coefficients.numpy(),
        result.basis.numpy(),
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    assert after <= before + 1e-12


def test_osaq_zero_spectrum_skips_without_modifying_weight():
    weight = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float64)
    hessian = torch.zeros((2, 2), dtype=torch.float64)

    result = osaq_preprocess(weight, hessian, return_aux=True)

    assert result.skipped is True
    assert result.k == 0
    assert result.total_energy == 0.0
    assert result.selected_energy == 0.0
    assert torch.equal(result.weight, weight)
    assert result.coefficients.shape == (2, 0)
    assert result.basis.shape == (0, 2)


def test_osaq_rejects_obviously_negative_spectrum():
    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian = torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64))

    with pytest.raises(ValueError, match="negative"):
        osaq_preprocess(weight, hessian)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_osaq_rejects_nonfinite_weight_and_hessian(bad):
    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian = torch.eye(2, dtype=torch.float64)
    weight[0, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        osaq_preprocess(weight, hessian)

    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian[1, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        osaq_preprocess(weight, hessian)


@pytest.mark.parametrize(
    "rows,cols,gamma,temperature,mu1,mu2",
    [
        (5, 7, 0.2, 0.1, 1e-3, 1e-3),
        (3, 9, 0.05, 0.05, 5e-4, 2e-3),
        (1, 4, 0.5, 0.5, 0.01, 0.0),
        (6, 5, 0.99, 0.2, 0.1, 0.1),
    ],
    ids=["small", "tail", "one-row-zero-mu2", "wide-gamma"],
)
def test_osaq_matches_independent_fp64_oracle(rows, cols, gamma, temperature, mu1, mu2):
    generator = torch.Generator().manual_seed(17 + rows * 100 + cols)
    weight = torch.randn((rows, cols), generator=generator, dtype=torch.float64)
    factor = torch.randn((cols, cols), generator=generator, dtype=torch.float64)

    hessian = factor.T @ factor
    expected_weight, expected_coefficients, basis, expected_k = _oracle_osaq(
        weight.numpy(),
        hessian.numpy(),
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    result = osaq_preprocess(
        weight,
        hessian,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        return_aux=True,
    )
    assert result.k == expected_k
    assert np.max(np.abs(_np64(result.weight) - expected_weight)) <= 1e-10
    assert np.max(np.abs(_np64(result.coefficients) - expected_coefficients)) <= 1e-10
    assert result.total_energy == pytest.approx(
        float(np.abs(np.linalg.eigvalsh(hessian.numpy())).sum()), rel=1e-12
    )
    assert result.selected_energy >= gamma * result.total_energy - 1e-10


def test_osaq_includes_entire_boundary_eigenvalue_cluster():
    hessian = torch.diag(torch.tensor([0.2, 0.5, 0.5, 10.0], dtype=torch.float64))
    weight = torch.tensor([[1.0, -1.0, 0.5, 2.0]], dtype=torch.float64)

    # total energy is 11.2; 0.06 * 11.2 = 0.672 crosses the two 0.5 modes.
    result = osaq_preprocess(
        weight,
        hessian,
        gamma=0.06,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
        return_aux=True,
    )
    assert result.k == 3
    assert result.selected_energy == pytest.approx(1.2, rel=0, abs=1e-12)
    assert result.energy_fraction == pytest.approx(1.2 / 11.2, rel=0, abs=1e-12)


def test_osaq_objective_never_increases_and_matches_oracle():
    generator = torch.Generator().manual_seed(31)
    rows, cols = 8, 6
    weight = torch.randn((rows, cols), generator=generator, dtype=torch.float64)

    factor = torch.randn((cols, 2), generator=generator, dtype=torch.float64)
    hessian = factor @ factor.T
    expected_weight, expected_coefficients, basis, _ = _oracle_osaq(
        weight.numpy(),
        hessian.numpy(),
        gamma=0.1,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
    )
    result = osaq_preprocess(
        weight, hessian, gamma=0.1, temperature=0.1, mu1=1e-3, mu2=1e-3, return_aux=True,
    )
    assert np.max(np.abs(_np64(result.weight) - expected_weight)) <= 1e-10

    before = _oracle_objective(
        weight.numpy(),
        np.zeros((rows, result.k)),
        result.basis.numpy(),
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
    )
    after = _oracle_objective(
        weight.numpy(),
        result.coefficients.numpy(),
        result.basis.numpy(),
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
    )
    assert after <= before + 1e-12
    assert after <= _oracle_objective(
        weight.numpy(),
        expected_coefficients,
        basis,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
    ) + 1e-10


def test_osaq_preserves_dtype_device_and_input_immutability():
    weight = torch.randn((4, 5), dtype=torch.float32)
    factor = torch.randn((5, 5), dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(5)
    weight_before = weight.clone()
    hessian_before = hessian.clone()

    result = osaq_preprocess(weight, hessian)

    assert result.weight.dtype == weight.dtype
    assert result.weight.device == weight.device
    assert result.weight.shape == weight.shape
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)


def test_osaq_accepts_strided_weight_and_is_repeatable():
    storage = torch.randn((7, 4), dtype=torch.float64)

    weight = storage.T
    assert not weight.is_contiguous()
    factor = torch.randn((7, 7), dtype=torch.float64)

    hessian = factor.T @ factor + torch.eye(7, dtype=torch.float64)
    first = osaq_preprocess(weight, hessian)
    second = osaq_preprocess(weight, hessian)

    assert torch.equal(first.weight, second.weight)
    assert first.k == second.k
    assert first.selected_energy == second.selected_energy


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gamma": 0.0}, "gamma"),
        ({"gamma": 1.0}, "gamma"),
        ({"gamma": float("nan")}, "gamma"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"mu1": 0.0}, "mu1"),
        ({"mu1": float("nan")}, "mu1"),
        ({"mu2": 0.0}, "mu2"),
        ({"dtype": "float16"}, "dtype"),
        ({"solver": "awq"}, "solver"),
        ({"device": ""}, "device"),
    ],
)
def test_osaq_config_validates_options(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        OSAQConfig(**kwargs)


def test_osa_config_accepts_nested_shapes_and_serializes():
    defaults = OSAQConfig()
    assert defaults.gamma == 1e-4
    assert defaults.temperature == 0.1
    assert defaults.mu1 == 1e-3
    assert defaults.mu2 == 1e-3
    assert defaults.dtype == "float64"
    assert defaults.solver == "gptq"

    config = GPTQConfig(
        bits=4,
        group_size=128,
        osaq={
            "gamma": 0.002,
            "temperature": 0.2,
            "mu1": 0.01,
            "mu2": 0.02,
            "dtype": "float32",
            "solver": "rtn",
        },
    )
    assert isinstance(config.osaq, OSAQConfig)
    assert config.osaq.gamma == 0.002
    assert config.osaq.solver == "rtn"
    payload = config.to_dict()
    assert payload["meta"]["osaq"] == config.osaq.meta_payload()
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, GPTQConfig)
    assert restored.osaq == config.osaq


def test_osa_config_absent_from_meta_when_disabled():
    payload = GPTQConfig(bits=4, group_size=128, osaq=None).to_dict()
    assert "osaq" not in payload["meta"]


def test_osa_config_rejects_incompatible_solver_options():
    from gptqmodel.quantization.config import (
        AstroConfig,
        DRQConfig,
        FOEMConfig,
        GPTAQConfig,
        GSQConfig,
        JointQConfig,
        MagRConfig,
        MoEQuantConfig,
    )

    for kwargs, fragment in [
        ({"gptaq": GPTAQConfig()}, "gptaq"),
        ({"foem": FOEMConfig()}, "foem"),
        ({"jointq": JointQConfig()}, "jointq"),
        ({"magr": MagRConfig()}, "magr"),
        ({"astro": AstroConfig()}, "astro"),
        ({"drq": DRQConfig()}, "drq"),
        ({"gsq": GSQConfig(enabled=True)}, "GSQ"),
        ({"moequant": MoEQuantConfig()}, "moequant"),
        ({"mock_quantization": True}, "mock"),
    ]:
        with pytest.raises(ValueError, match=fragment):
            GPTQConfig(bits=4, group_size=128, osaq=OSAQConfig(), **kwargs)

    with pytest.raises(ValueError, match="osaq"):
        GPTQConfig(bits=4, group_size=128, astro=AstroConfig(), osaq=OSAQConfig())


def test_osa_config_rejects_rtn_solver_with_gptq_orderings():
    for kwargs, fragment in [
        ({"desc_act": True}, "desc_act"),
        ({"static_groups": True}, "static_groups"),
        ({"act_group_aware": True}, "act_group_aware"),
    ]:
        with pytest.raises(ValueError, match=fragment):
            GPTQConfig(
                bits=4,
                group_size=128,
                osaq=OSAQConfig(solver="rtn"),
                **kwargs,
            )


def _run_gptq(weight, rows, osaq, *, pad_cols=0):
    layer = nn.Linear(rows.shape[1], weight.shape[0], bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        osaq=osaq,
        fallback=None,
        offload=OffloadConfig(enabled=False),
        mse=0,
    )
    if pad_cols:
        layer._tp_pad_info = {"pad_cols": pad_cols, "original_columns": weight.shape[1]}
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(rows, None)
    return task, layer


def test_gptq_osaq_gptq_solver_changes_codes_and_releases_hessian():
    torch.manual_seed(41)
    weight = torch.randn((4, 8))
    rows = torch.randn((12, 8))

    plain_task, _ = _run_gptq(weight, rows, None)
    plain = plain_task.quantize()
    assert plain_task.H is None

    osaq_task, _ = _run_gptq(weight, rows, OSAQConfig(dtype="float64"))
    osaq = osaq_task.quantize()
    assert osaq_task.H is None
    for left, right in zip(plain[:4], osaq[:4], strict=True):
        assert left.shape == right.shape
    assert not torch.equal(plain[0], osaq[0])


def test_gptq_osaq_rtn_solver_skips_hessian_inverse_and_keeps_layout():
    from gptqmodel.quantization.config import FallbackStrategy

    torch.manual_seed(47)
    weight = torch.randn((4, 8))
    rows = torch.randn((12, 8))

    plain_task, _ = _run_gptq(weight, rows, None)
    plain_task.finalize_hessian()
    expected = plain_task._fallback_quantize(FallbackStrategy.RTN, 128)

    osaq_task, _ = _run_gptq(
        weight,
        rows,
        OSAQConfig(solver="rtn", gamma=0.2, temperature=0.1, dtype="float64"),
    )

    def fail_inverse(hessian):
        raise AssertionError("OSAQ+RTN must not invert the Hessian")

    osaq_task.hessian_inverse = fail_inverse
    actual = osaq_task.quantize()
    assert actual[0].shape == expected[0].shape
    assert not torch.equal(actual[0], expected[0])
    assert osaq_task.H is None


def test_gptq_osaq_rtn_excludes_tp_padding_from_the_solve():
    weight = torch.tensor([[3.0, -2.0, 1.0, 1.5, 2.0, -0.5]])
    rows = torch.diag(torch.tensor([0.5, 0.7, 1.2, 1.4, 1.6, 1.8]))
    cfg = OSAQConfig(gamma=0.1, temperature=1.0, solver="rtn")

    control, _ = _run_gptq(weight, rows, cfg)
    expected = control.quantize()
    padded, _ = _run_gptq(weight, rows, cfg, pad_cols=2)
    assert padded.columns == 8
    actual = padded.quantize()

    assert padded.osaq_diagnostics["k"] == control.osaq_diagnostics["k"]
    for value, reference in zip(actual[:4], expected[:4], strict=True):
        torch.testing.assert_close(value, reference, atol=0, rtol=0)


def test_gptq_osaq_zero_energy_falls_back_to_source_weight():
    torch.manual_seed(53)
    weight = torch.randn((4, 8))
    rows = torch.zeros((12, 8))

    plain_task, _ = _run_gptq(weight, rows, None)
    plain_task.finalize_hessian()
    from gptqmodel.quantization.config import FallbackStrategy

    expected = plain_task._fallback_quantize(FallbackStrategy.RTN, 128)
    osaq_task, _ = _run_gptq(
        weight, rows, OSAQConfig(solver="rtn", gamma=0.2, dtype="float64")
    )
    actual = osaq_task.quantize()
    for left, right in zip(actual[:4], expected[:4], strict=True):
        assert torch.equal(left, right)


def test_gptq_osaq_does_not_modify_live_module_weight():
    torch.manual_seed(59)
    layer = nn.Linear(8, 4, bias=False)
    original = layer.weight.detach().clone()
    rows = torch.randn((12, 8))
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        osaq=OSAQConfig(dtype="float64"),
        fallback=None,
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(rows, None)
    task.quantize()
    assert torch.equal(layer.weight.detach(), original)
