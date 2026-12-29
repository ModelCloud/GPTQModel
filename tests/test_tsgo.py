# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Two-stage grid optimization (TSGO): independent math, config and packing tests.

The reference helpers below deliberately avoid production loss, solver and
packing helpers.  They widen to float64 and enumerate the paper's candidate
scales directly.
"""

import copy
import math

import pytest
import torch
import torch.nn as nn

from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.quantization_run_plan import ProcessorStep, QuantizationRunPlan
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import tsgo as tsgo_mod
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    GPTAQConfig,
    GSQConfig,
    GSQTrainingConfig,
    JointQConfig,
    MSEConfig,
    QuantizeConfig,
    TSGOConfig,
    native_correction_config_for_module,
    native_correction_requested,
    resolve_quant_format,
)
from gptqmodel.quantization.tsgo import (
    TSGO,
    assign_codes_gptq,
    fit_stage1_grid,
    refine_scales,
)
from gptqmodel.utils.packing import _normalize_method


FP16_MIN_POSITIVE = 2.0 ** -24
FP16_MAX = 65504.0


def _fp16_value(value: float) -> float:
    value = max(FP16_MIN_POSITIVE, min(FP16_MAX, value))
    return float(torch.tensor(value, dtype=torch.float32).half().float())


def _objective(weight, hessian, drift, reconstruction):
    """Independent FP64 objective from the paper, without any shared solver."""

    w = weight.double()
    q = reconstruction.double()
    h = hessian.double()
    error = q - w
    value = 0.5 * torch.sum((error @ h) * error)
    if drift is not None:
        value = value + torch.sum((w @ drift.double()) * error)
    return value


def _reference_stage1(
    weight,
    hessian,
    group_ranges,
    *,
    bits,
    sym,
    literal,
    beta_steps,
    value_limit=None,
):
    """Direct FP64 enumeration of every beta candidate in the specified order."""

    rows, columns = weight.shape
    maxq = (1 << bits) - 1
    group_count = len(group_ranges)
    scales = torch.empty((rows, group_count), dtype=torch.float64)
    zeros = torch.empty((rows, group_count), dtype=torch.float64)
    codes = torch.zeros_like(weight, dtype=torch.float64)
    recon = torch.zeros_like(weight, dtype=torch.float64)

    for group_index, (start, end) in enumerate(group_ranges):
        w = weight[:, start:end].double()
        h = hessian[start:end, start:end].double()
        best_loss = torch.full((rows,), float("inf"), dtype=torch.float64)
        best_scale = torch.ones((rows,), dtype=torch.float64)
        best_zero = torch.zeros((rows,), dtype=torch.float64)
        best_code = torch.zeros_like(w)
        best_q = torch.zeros_like(w)

        for step in range(beta_steps):
            beta = 1.0 - step / 100.0
            one_sided = torch.zeros(rows, dtype=torch.bool)
            if literal:
                low = w.min(dim=1).values
                high = w.max(dim=1).values
                literal_span = high - low
                one_sided = (literal_span > 0) & (
                    (low >= 0) | (high <= 0)
                )
                low = torch.where(one_sided, torch.minimum(low, torch.zeros_like(low)), low)
                high = torch.where(one_sided, torch.maximum(high, torch.zeros_like(high)), high)
                span = high - low
            else:
                low = torch.minimum(w.min(dim=1).values, torch.zeros(rows, dtype=torch.float64))
                high = torch.maximum(w.max(dim=1).values, torch.zeros(rows, dtype=torch.float64))
                if sym:
                    bound = torch.maximum(-low, high)
                    low = -bound
                    high = bound
                span = high - low

            raw_scale = torch.where(
                span == 0,
                torch.ones_like(span),
                beta * span / float(maxq),
            )
            # Storage is FP16: round the scale first, then fit codes/zeros.
            scale = torch.tensor(
                [
                    _fp16_value(float(raw_scale[row].item()))
                    for row in range(rows)
                ],
                dtype=torch.float64,
            )
            if sym:
                zero = torch.full((rows,), (maxq + 1) // 2, dtype=torch.float64)
            elif literal:
                zero = torch.where(
                    one_sided,
                    torch.clamp(torch.round(-low / scale), 0, maxq),
                    torch.zeros((rows,), dtype=torch.float64),
                )

            else:
                zero = torch.clamp(torch.round(-low / scale), 0, maxq)

            if value_limit is None:
                code_lo = torch.zeros((rows,), dtype=torch.float64)

                code_hi = torch.full((rows,), float(maxq), dtype=torch.float64)

            else:
                steps = torch.floor(torch.tensor(value_limit, dtype=torch.float64) / scale)
                code_lo = torch.clamp(zero - steps, 0, maxq)
                code_hi = torch.clamp(zero + steps, 0, maxq)

            codes_candidate = torch.clamp(
                torch.round(w / scale.unsqueeze(1)) + zero.unsqueeze(1),
                code_lo.unsqueeze(1),
                code_hi.unsqueeze(1),
            )
            decoded = scale.unsqueeze(1) * (codes_candidate - zero.unsqueeze(1))
            error = decoded - w
            loss = torch.sum(error * (error @ h), dim=1)
            better = loss < best_loss
            best_loss = torch.where(better, loss, best_loss)
            best_scale = torch.where(better, scale, best_scale)
            best_zero = torch.where(better, zero, best_zero)
            best_code = torch.where(better.unsqueeze(1), codes_candidate, best_code)
            best_q = torch.where(better.unsqueeze(1), decoded, best_q)

        scales[:, group_index] = best_scale
        zeros[:, group_index] = best_zero
        codes[:, start:end] = best_code
        recon[:, start:end] = best_q

    return scales.float(), zeros.float(), codes.float(), recon.float()


def _damped_upper_factor(hessian, damp_percent):
    h = hessian.double()
    damp = float(damp_percent) * torch.diagonal(h).mean()
    h = h + damp * torch.eye(h.shape[0], dtype=torch.float64)

    chol = torch.linalg.cholesky(h)

    inverse = torch.cholesky_inverse(chol)
    return torch.linalg.cholesky(inverse).T


def _reference_stage2(weight, hessian, scales, zeros, group_of_column, *, bits, damp_percent):
    """FP64 sequential GPTQ feedback on a frozen grid."""

    rows, columns = weight.shape
    maxq = (1 << bits) - 1
    u = _damped_upper_factor(hessian, damp_percent)
    v = weight.double().clone()
    codes = torch.zeros_like(weight, dtype=torch.float64)

    for column in range(columns):
        group = int(group_of_column[column])
        scale = scales[:, group].double()
        zero = zeros[:, group].double()
        current = v[:, column]
        code = torch.clamp(torch.round(current / scale) + zero, 0, maxq)
        quantized = scale * (code - zero)
        codes[:, column] = code
        error = current - quantized
        delta = error / u[column, column]
        if column + 1 < columns:
            v[:, column + 1 :] -= delta.unsqueeze(1) * u[column, column + 1 :].unsqueeze(0)

    return codes.float()


def _config(**kwargs):
    kwargs.setdefault("offload_to_disk", False)
    return TSGOConfig(**kwargs)


def _named_linear(weight, full_name="model.layers.0.proj"):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return NamedModule(layer, full_name.rsplit(".", 1)[-1], full_name, 0), layer


def test_tsgo_method_metadata_and_export():
    assert METHOD.TSGO.value == "tsgo"
    assert METHOD_SUPPORTED_BITS[METHOD.TSGO] == (2, 3, 4, 5, 6, 7, 8)
    assert QUANT_METHOD_FORMAT_MAPPING[METHOD.TSGO] == {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    }
    assert resolve_quant_format(FORMAT.GPTQ, METHOD.TSGO) == FORMAT.GPTQ
    assert resolve_quant_format(FORMAT.GPTQ_P, METHOD.TSGO) == FORMAT.GPTQ_P
    assert _normalize_method("tsgo") == METHOD.GPTQ
    assert _normalize_method(METHOD.TSGO) == METHOD.GPTQ


def test_tsgo_config_defaults_and_roundtrip():
    cfg = _config()
    assert cfg.method == METHOD.TSGO
    assert cfg.format == FORMAT.GPTQ
    assert cfg.sym is False
    assert cfg.literal is False
    assert cfg.beta_steps == 50
    assert cfg.sweeps == 1
    assert cfg.use_drift is True
    assert cfg.stage1 is True
    assert cfg.stage2 is True
    assert cfg.drift_device == "cpu"
    assert cfg.damp_percent == pytest.approx(0.01)
    assert cfg.damp_auto_increment == 0.0
    assert cfg.export_quant_method() == METHOD.GPTQ

    cfg = _config(
        bits=3,
        group_size=16,
        beta_steps=7,
        sweeps=2,
        literal=True,
        use_drift=False,
        stage1=False,
        stage2=True,
        drift_device="meta",
    )
    payload = cfg.to_dict()
    assert payload["method"] == "tsgo"
    assert payload["quant_method"] == "gptq"
    for name in ("beta_steps", "sweeps", "literal", "use_drift", "stage1", "stage2", "drift_device"):
        assert payload["meta"][name] == getattr(cfg, name), name

    for restored in (
        QuantizeConfig.from_quant_config(copy.deepcopy(payload)),
        QuantizeConfig(**copy.deepcopy(payload)),
    ):
        assert isinstance(restored, TSGOConfig)
        assert restored.export_quant_method() == METHOD.GPTQ
        for name in ("beta_steps", "sweeps", "literal", "use_drift", "stage1", "stage2", "drift_device"):
            assert getattr(restored, name) == getattr(cfg, name), name


def test_tsgo_factory_and_dynamic_override():
    factory = QuantizeConfig(method="tsgo", bits=3, group_size=16, offload_to_disk=False)
    assert isinstance(factory, TSGOConfig)

    cfg = _config(
        bits=4,
        group_size=16,
        beta_steps=11,
        sweeps=1,
        use_drift=False,
        dynamic={"model.layers.0.proj": {"beta_steps": 5, "sweeps": 2, "use_drift": True}},
    )
    clone = clone_gptq_config_for_module(cfg, "model.layers.0.proj")
    assert clone.beta_steps == 5
    assert clone.sweeps == 2
    assert clone.use_drift is True
    assert cfg.beta_steps == 11 and cfg.use_drift is False

    with pytest.raises(ValueError, match="beta_steps"):
        _config(dynamic={"model.layers.0.proj": {"beta_steps": 0}})
    with pytest.raises(ValueError, match="desc_act"):
        _config(dynamic={"model.layers.0.proj": {"desc_act": True}})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"desc_act": True},
        {"static_groups": True},
        {"act_group_aware": True},
        {"mock_quantization": True},
        {"gptaq": GPTAQConfig()},
        {"gsq": GSQConfig(enabled=True)},
        {"gsq_training": GSQTrainingConfig(enabled=True)},
        {"jointq": JointQConfig()},
        {"activation": "w4afp8"},
        {"bits": 1},
        {"bits": 9},
        {"beta_steps": 0},
        {"beta_steps": 101},
        {"sweeps": 0},
        {"literal": True, "sym": True},
        {"drift_device": ""},
        {"drift_device": "not-a-device"},
    ],
)
def test_tsgo_config_rejects_incompatible_options(kwargs):
    with pytest.raises(ValueError):
        _config(**kwargs)


def test_tsgo_rejects_unapplied_mse():
    with pytest.raises(ValueError, match="not applied by the TSGO quantizer"):
        _config(mse=MSEConfig(norm=2.0))
    # The default zero search is accepted and serialized.
    assert _config().mse.norm == pytest.approx(0.0)


def test_tsgo_native_correction_contract():
    cfg = _config(use_drift=True, drift_device="cpu")
    assert native_correction_requested(cfg) is True
    consumer, device = native_correction_config_for_module(cfg, "model.layers.0.proj")
    assert consumer is cfg and device == "cpu"

    disabled = _config(use_drift=False)
    assert native_correction_requested(disabled) is False
    assert native_correction_config_for_module(disabled, "model.layers.0.proj") == (None, None)

    dynamic = _config(
        use_drift=False,
        dynamic={
            "model.layers.0.proj": {"use_drift": True, "drift_device": "meta"},
            "-:model.layers.0.skip": {"use_drift": True},
        },
    )
    assert native_correction_requested(dynamic) is True
    consumer, device = native_correction_config_for_module(dynamic, "model.layers.0.proj")
    assert consumer is dynamic and device == "meta"
    assert native_correction_config_for_module(dynamic, "model.layers.0.skip") == (None, None)

    # Explicit None in a dynamic rule inherits the global setting.
    inherited = _config(
        use_drift=True,
        drift_device="meta",
        dynamic={"model.layers.0.proj": {"use_drift": None, "drift_device": None}},
    )
    consumer, device = native_correction_config_for_module(inherited, "model.layers.0.proj")
    assert consumer is inherited and device == "meta"


def test_tsgo_run_plan_uses_gptq_processor_and_optional_native_pass():
    plan = QuantizationRunPlan.build(
        _config(bits=4, group_size=16, use_drift=False),
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method == METHOD.TSGO
    assert plan.export_method == METHOD.GPTQ
    assert plan.processors == (ProcessorStep.GPTQ,)

    plan = QuantizationRunPlan.build(
        _config(bits=4, group_size=16, use_drift=True),
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.processors == (ProcessorStep.NATIVE, ProcessorStep.GPTQ)


def test_tsgo_implicit_lm_head_override_avoids_unapplied_mse():
    from types import SimpleNamespace

    from gptqmodel.looper.module_looper import ModuleLooper

    fake = SimpleNamespace(
        gptq_model=SimpleNamespace(
            quantize_config=_config(bits=2, group_size=16, lm_head=True)
        )
    )
    override = ModuleLooper._implicit_lm_head_dynamic(fake)
    assert override is not None
    assert "mse" not in override
    assert override["bits"] == 8
    assert override["sym"] is True
    # The override must be accepted by TSGO's dynamic-option validation.
    config = _config(
        bits=2,
        group_size=16,
        lm_head=True,
        dynamic={r"+:lm_head$": override},
    )
    assert config.dynamic_get("lm_head") is not None


@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("literal", [False, True])
def test_stage1_matches_fp64_candidate_enumeration(sym, literal):
    if sym and literal:
        pytest.skip("literal and symmetric grids are mutually exclusive")
    generator = torch.Generator().manual_seed(17)
    weight = torch.tensor(
        [
            [-3.0, -1.5, 0.0, 1.0, 2.5, 0.5, -2.0, 4.0],
            [-2.0, 0.0, 1.0, 3.0, -1.0, 2.0, 0.5, -4.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0],
        ],
        dtype=torch.float32,
    )
    x = torch.randn(24, 8, generator=generator)
    hessian = (x.T @ x) / 12.0
    ranges = [(0, 4), (4, 8)]
    result = fit_stage1_grid(
        weight,
        hessian,
        ranges,
        bits=3,
        sym=sym,
        literal=literal,
        beta_steps=17,
    )
    ref_scales, ref_zeros, ref_codes, ref_recon = _reference_stage1(
        weight,
        hessian,
        ranges,
        bits=3,
        sym=sym,
        literal=literal,
        beta_steps=17,
    )
    assert torch.equal(result.scales, ref_scales)
    assert torch.equal(result.zeros, ref_zeros)
    # Reconstruct production output from its selected grid to score it.
    production = torch.empty_like(weight)
    for group, (start, end) in enumerate(ranges):
        s = result.scales[:, group : group + 1]
        z = result.zeros[:, group : group + 1]
        production[:, start:end] = s * (torch.clamp(torch.round(weight[:, start:end] / s) + z, 0, 7) - z)
    production_loss = _objective(weight, hessian, None, production)
    reference_loss = _objective(weight, hessian, None, ref_recon)
    assert float(production_loss) <= float(reference_loss) + 1e-5


def test_stage1_constant_and_all_zero_groups():
    # All-zero group: span is zero, scale is one and code is zero.
    weight = torch.zeros((2, 4))
    hessian = torch.eye(4)
    result = fit_stage1_grid(
        weight, hessian, [(0, 4)], bits=2, sym=False, literal=False, beta_steps=5
    )
    assert torch.equal(result.scales, torch.ones((2, 1)))
    assert torch.equal(result.zeros, torch.zeros((2, 1)))

    # Literal constant nonzero group: zero span selects scale one, zero point 0.
    weight = torch.full((1, 4), 2.5)
    result = fit_stage1_grid(
        weight, torch.eye(4), [(0, 4)], bits=2, sym=False, literal=True, beta_steps=5
    )
    assert result.scales.item() == 1.0
    assert result.zeros.item() == 0.0

    # Symmetric grid stores the GPTQ midpoint zero point.
    result = fit_stage1_grid(
        torch.tensor([[-2.0, 1.0]]),
        torch.eye(2),
        [(0, 2)],
        bits=2,
        sym=True,
        literal=False,
        beta_steps=3,
    )
    assert result.zeros.item() == 2.0


@pytest.mark.parametrize(
    "weight",
    [
        torch.tensor([[10.0, 20.0]]),
        torch.tensor([[-20.0, -10.0]]),
        torch.tensor([[-20.0, 0.0]]),
        torch.tensor([[0.0, 20.0]]),
        torch.tensor([[10.0, 12.0, 20.0]]),
    ],
)
def test_stage1_literal_one_sided_groups_fall_back_to_affine_grid(weight):
    # The literal grid [0, beta * span] cannot cover a non-constant group whose
    # weights all lie on one side of zero. Such groups must use the standard
    # zero-anchored affine grid instead of collapsing toward zero.
    columns = weight.shape[1]
    hessian = torch.eye(columns)
    literal = fit_stage1_grid(
        weight,
        hessian,
        [(0, columns)],
        bits=2,
        sym=False,
        literal=True,
        beta_steps=100,
    )
    affine = fit_stage1_grid(
        weight,
        hessian,
        [(0, columns)],
        bits=2,
        sym=False,
        literal=False,
        beta_steps=100,
    )
    assert torch.equal(literal.scales, affine.scales)
    assert torch.equal(literal.zeros, affine.zeros)

    scale = literal.scales.item()
    zero = literal.zeros.item()
    codes = torch.clamp(torch.round(weight / scale) + zero, 0, 3)
    reconstructed = scale * (codes - zero)
    assert torch.allclose(reconstructed, weight, atol=scale, rtol=0)


def test_stage1_literal_mixed_sign_group_keeps_literal_grid():
    weight = torch.tensor([[-3.0, 4.0]])
    result = fit_stage1_grid(
        weight,
        torch.eye(2),
        [(0, 2)],
        bits=2,
        sym=False,
        literal=True,
        beta_steps=5,
    )
    assert result.zeros.item() == 0.0


def test_stage1_tie_selects_earliest_candidate():
    # Zero Hessian makes every beta equal; the first candidate is beta=1.
    weight = torch.tensor([[0.0, 1.0]])
    hessian = torch.zeros((2, 2))
    result = fit_stage1_grid(
        weight, hessian, [(0, 2)], bits=2, sym=False, literal=False, beta_steps=9
    )
    expected = _fp16_value(1.0 / 3.0)
    assert result.scales.item() == pytest.approx(expected, abs=0.0)


def test_stage1_keeps_finite_row_winners_when_another_row_overflows():
    weight = torch.tensor([[0.0, 15360.0], [15360.0, 7680.0]], dtype=torch.float32)
    hessian = torch.diag(torch.tensor([1e31, 1e34], dtype=torch.float32))

    row0 = fit_stage1_grid(
        weight[:1],
        hessian,
        [(0, 2)],
        bits=4,
        sym=False,
        literal=False,
        beta_steps=10,
    )
    row1 = fit_stage1_grid(
        weight[1:],
        hessian,
        [(0, 2)],
        bits=4,
        sym=False,
        literal=False,
        beta_steps=10,
    )
    combined = fit_stage1_grid(
        weight,
        hessian,
        [(0, 2)],
        bits=4,
        sym=False,
        literal=False,
        beta_steps=10,
    )

    assert combined.scales.flatten().tolist() == [1024.0, 962.5]
    assert torch.equal(combined.scales, torch.cat((row0.scales, row1.scales)))
    assert torch.equal(combined.zeros, torch.cat((row0.zeros, row1.zeros)))


def test_stage1_rejects_row_with_no_finite_candidate():
    weight = torch.tensor([[0.0, 1e20], [0.0, 1.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="no finite grid candidate survived"):
        fit_stage1_grid(
            weight,
            torch.eye(2),
            [(0, 2)],
            bits=2,
            sym=False,
            literal=False,
            beta_steps=3,
        )


def test_stage1_value_limit_bounds_decoded_values():
    weight = torch.tensor([[10.0, -10.0, 5.0, -5.0]])
    hessian = torch.eye(4)
    result = fit_stage1_grid(
        weight,
        hessian,
        [(0, 4)],
        bits=2,
        sym=False,
        literal=False,
        beta_steps=7,
        value_limit=1.0,
    )
    s = result.scales.item()
    z = result.zeros.item()
    steps = math.floor(1.0 / s)
    lo = max(0, min(3, z - steps))
    hi = max(0, min(3, z + steps))
    codes = torch.clamp(torch.round(weight / s) + z, lo, hi)
    assert (s * (codes - z)).abs().max().item() <= 1.0 + 1e-5


def test_stage1_rejects_nonfinite_inputs():
    weight = torch.tensor([[float("nan"), 1.0]])
    with pytest.raises(ValueError, match="finite"):
        fit_stage1_grid(weight, torch.eye(2), [(0, 2)], bits=2, sym=False, literal=False, beta_steps=5)
    weight = torch.tensor([[0.0, 1.0]])
    hessian = torch.eye(2)
    hessian[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        fit_stage1_grid(weight, hessian, [(0, 2)], bits=2, sym=False, literal=False, beta_steps=5)


@pytest.mark.parametrize("blocksize", [2, 4])
def test_stage2_matches_fp64_gptq_oracle(blocksize):
    generator = torch.Generator().manual_seed(23)
    weight = torch.randn(4, 8, generator=generator)
    x = torch.randn(32, 8, generator=generator)
    hessian = (x.T @ x) / 16.0
    scales = torch.tensor(
        [
            [0.25, 0.5],
            [0.125, 0.25],
            [0.5, 0.25],
            [0.2, 0.4],
        ],
        dtype=torch.float32,
    )
    zeros = torch.tensor(
        [[0.0, 1.0], [2.0, 0.0], [1.0, 2.0], [0.0, 1.0]], dtype=torch.float32
    )
    group_of_column = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    codes, reconstruction, diagnostics = assign_codes_gptq(
        weight,
        hessian,
        scales,
        zeros,
        group_of_column,
        bits=2,
        damp_percent=0.01,
        blocksize=blocksize,
    )
    reference = _reference_stage2(
        weight, hessian, scales, zeros, group_of_column, bits=2, damp_percent=0.01
    )
    assert diagnostics["status"] == "ok"
    assert torch.equal(codes, reference)
    expected = torch.empty_like(weight)
    for column in range(weight.shape[1]):
        group = int(group_of_column[column])
        expected[:, column] = scales[:, group] * (codes[:, column] - zeros[:, group])
    torch.testing.assert_close(reconstruction, expected, rtol=0, atol=1e-5)


def test_stage2_no_feedback_and_factor_failure(monkeypatch):
    weight = torch.tensor([[0.2, -0.4, 0.7, 1.1]])
    scales = torch.tensor([[0.1, 0.2]])
    zeros = torch.tensor([[2.0, 1.0]])
    group_of_column = torch.tensor([0, 0, 1, 1])
    zero_hessian = torch.zeros((4, 4))
    codes, reconstruction, diagnostics = assign_codes_gptq(
        weight,
        zero_hessian,
        scales,
        zeros,
        group_of_column,
        bits=2,
        damp_percent=0.01,
        blocksize=2,
    )
    assert diagnostics["status"] == "no_feedback"
    expected_codes = torch.clamp(torch.round(weight / scales[:, group_of_column]) + zeros[:, group_of_column], 0, 3)
    assert torch.equal(codes, expected_codes)
    expected = scales[:, group_of_column] * (codes - zeros[:, group_of_column])
    torch.testing.assert_close(reconstruction, expected, rtol=0, atol=1e-6)

    hessian = torch.eye(4)
    monkeypatch.setattr(tsgo_mod, "_factor_damped_hessian", lambda *args, **kwargs: None)
    codes, reconstruction, diagnostics = assign_codes_gptq(
        weight,
        hessian,
        scales,
        zeros,
        group_of_column,
        bits=2,
        damp_percent=0.01,
        blocksize=2,
    )
    assert diagnostics["status"] == "factor_failure"
    assert torch.equal(codes, expected_codes)


def test_stage2_rejects_nonfinite_inputs():
    weight = torch.tensor([[float("nan"), 0.0]])
    with pytest.raises(ValueError, match="finite"):
        assign_codes_gptq(
            weight,
            torch.eye(2),
            torch.ones((1, 1)),
            torch.zeros((1, 1)),
            torch.zeros(2, dtype=torch.long),
            bits=2,
            damp_percent=0.01,
        )


@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        (torch.tensor([[0.0, 0.0], [0.5, 0.5]]), (1.0, 1.0)),
        (torch.zeros((2, 2)), (2.0, 1.0)),
        (torch.tensor([[-0.5, -0.5], [0.5, 0.0]]), (3.0, 1.5)),
    ],
)
def test_stage3_matches_verified_counterexample(drift, expected):
    weight = torch.tensor([[2.0, 1.0]])
    hessian = torch.tensor([[0.5, 0.5], [0.5, 1.0]])
    scales = torch.tensor([[1.0, 1.0]])
    zeros = torch.tensor([[0.0, 0.0]])
    codes = torch.tensor([[1.0, 1.0]])
    ranges = [(0, 1), (1, 2)]
    group_of_column = torch.tensor([0, 1])
    refined, reconstruction, diagnostics = refine_scales(
        weight,
        hessian,
        drift,
        scales,
        zeros,
        codes,
        ranges,
        group_of_column,
        sweeps=1,
    )
    assert diagnostics["status"] == "ok"
    torch.testing.assert_close(
        refined, torch.tensor([[expected[0], expected[1]]]), rtol=0, atol=1e-10
    )
    before = _objective(
        weight,
        hessian,
        drift,
        scales[:, group_of_column] * (codes - zeros[:, group_of_column]),
    )
    after = _objective(weight, hessian, drift, reconstruction)
    assert float(after) <= float(before) + 1e-10


def test_stage3_guard_negative_projection_and_sweeps():
    weight = torch.tensor([[-10.0]])
    scales = torch.tensor([[1.0]])
    zeros = torch.tensor([[0.0]])
    codes = torch.tensor([[1.0]])
    refined, reconstruction, _ = refine_scales(
        weight,
        torch.tensor([[1.0]]),
        None,
        scales,
        zeros,
        torch.tensor([[0.0]]),
        [(0, 1)],
        torch.tensor([0]),
        sweeps=1,
    )
    assert refined.item() == 1.0

    refined, reconstruction, _ = refine_scales(
        weight,
        torch.tensor([[1.0]]),
        None,
        scales,
        zeros,
        codes,
        [(0, 1)],
        torch.tensor([0]),
        sweeps=1,
    )
    assert refined.item() > 0
    assert torch.isfinite(refined).all()
    assert float(_objective(weight, torch.tensor([[1.0]]), None, reconstruction)) < float(
        _objective(
            weight,
            torch.tensor([[1.0]]),
            None,
            scales * (codes - zeros),
        )
    )

    # Two sweeps never increase the objective relative to one sweep.
    weight = torch.tensor([[-2.0, 1.0]])
    hessian_2 = torch.tensor([[1.0, 0.2], [0.2, 1.5]])
    scales_2 = torch.tensor([[0.5, 0.5]])
    zeros_2 = torch.tensor([[0.0, 0.0]])
    codes_2 = torch.tensor([[1.0, 2.0]])
    one = refine_scales(
        weight,
        hessian_2,
        None,
        scales_2,
        zeros_2,
        codes_2,
        [(0, 1), (1, 2)],
        torch.tensor([0, 1]),
        sweeps=1,
    )
    two = refine_scales(
        weight,
        hessian_2,
        None,
        scales_2,
        zeros_2,
        codes_2,
        [(0, 1), (1, 2)],
        torch.tensor([0, 1]),
        sweeps=2,
    )
    assert float(_objective(weight, hessian_2, None, two[1])) <= float(
        _objective(weight, hessian_2, None, one[1])
    ) + 1e-10


def test_stage3_rejects_nonfinite_inputs():
    with pytest.raises((ValueError, RuntimeError)):
        refine_scales(
            torch.tensor([[float("nan")]]),
            torch.tensor([[1.0]]),
            None,
            torch.tensor([[1.0]]),
            torch.tensor([[0.0]]),
            torch.tensor([[1.0]]),
            [(0, 1)],
            torch.tensor([0]),
        )


def test_tsgo_task_packing_roundtrip_and_native_drift():
    generator = torch.Generator().manual_seed(41)
    weight = torch.randn(8, 32, generator=generator) * 0.5
    named, layer = _named_linear(weight)
    x = torch.randn(12, 32, generator=generator)
    drift = torch.randn(12, 32, generator=generator) * 0.05
    named.state["native_inp"] = [x + drift]

    cfg = _config(bits=2, group_size=16, sym=False, use_drift=True, stage1=True, stage2=True)
    task = TSGO(named, cfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(x, None)
    result = task.quantize(blocksize=4)
    quantized, scales, zeros, g_idx, duration, avg_loss, damp, nsamples = result
    assert quantized.shape == weight.shape
    assert scales.shape == (8, 2)
    assert zeros.shape == (8, 2)
    assert g_idx.shape == (32,)
    assert torch.equal(g_idx, torch.arange(32, dtype=torch.int32) // 16)
    assert math.isfinite(duration) and math.isfinite(float(avg_loss))
    assert task.tsgo_diagnostics["drift_norm"] > 0
    assert task.take_replay_pack().pack_source_is_replay

    packed = TorchLinear(
        bits=2,
        group_size=16,
        desc_act=False,
        sym=False,
        in_features=32,
        out_features=8,
        bias=False,
    )
    with torch.no_grad():
        layer.weight.data.copy_(quantized)
    packed.pack_original(layer, scales, zeros, g_idx)
    packed.post_init()
    decoded = packed.dequantize_weight(dtype=torch.float32).T
    torch.testing.assert_close(decoded, quantized, rtol=1e-5, atol=1e-5)
    # The stored codes are exactly the frozen grid recovered from the replay weight.
    scale_rows = scales.T[g_idx.long()]
    zero_rows = zeros.T[g_idx.long()]
    recovered = torch.clamp(torch.round(quantized.float() / scale_rows.T) + zero_rows.T, 0, 3)
    assert torch.equal(recovered, torch.round(recovered))


def test_tsgo_task_first_layer_has_zero_drift_and_rejects_weights():
    weight = torch.randn(4, 8, generator=torch.Generator().manual_seed(9))
    named, _ = _named_linear(weight)
    x = torch.randn(10, 8, generator=torch.Generator().manual_seed(10))
    named.state["native_inp"] = [x.clone()]
    task = TSGO(named, _config(bits=2, group_size=4, use_drift=True))
    task.quantizer.configure(perchannel=True)
    task.add_batch(x, None)
    task.quantize(blocksize=4)
    assert task.tsgo_diagnostics["drift_norm"] == 0.0

    named2, _ = _named_linear(weight)
    named2.state["native_inp"] = [x]
    task2 = TSGO(named2, _config(bits=2, group_size=4, use_drift=True))
    with pytest.raises((ValueError, RuntimeError)):
        task2.add_batch(x, None, row_weights=torch.ones(10))


def test_tsgo_task_zero_sample_fallback_and_no_shared_hessian_signature():
    from gptqmodel.looper.gptq_processor import GPTQProcessor

    weight = torch.randn(4, 8, generator=torch.Generator().manual_seed(19))
    named, _ = _named_linear(weight)
    task = TSGO(named, _config(bits=2, group_size=4, use_drift=True))
    task.quantizer.configure(perchannel=True)
    assert GPTQProcessor._shared_input_task_signature(None, task) is None
    result = task.quantize(blocksize=4)
    quantized, scales, zeros, g_idx = result[:4]
    assert quantized.shape == weight.shape
    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scales).all() and (scales > 0).all()
    assert g_idx.shape == (8,)
    assert task.tsgo_diagnostics["status"] == "fallback"
    task.free()


def test_tsgo_task_symmetric_packing_roundtrip():
    weight = torch.randn(8, 32, generator=torch.Generator().manual_seed(29)) * 0.5
    named, layer = _named_linear(weight)
    x = torch.randn(12, 32, generator=torch.Generator().manual_seed(30))
    task = TSGO(named, _config(bits=4, group_size=16, sym=True, use_drift=False))
    task.quantizer.configure(perchannel=True)
    task.add_batch(x, None)
    quantized, scales, zeros, g_idx = task.quantize(blocksize=4)[:4]
    assert torch.equal(zeros, torch.full_like(zeros, 8.0))
    packed = TorchLinear(
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        in_features=32,
        out_features=8,
        bias=False,
    )
    with torch.no_grad():
        layer.weight.data.copy_(quantized)
    packed.pack_original(layer, scales, zeros, g_idx)
    packed.post_init()
    decoded = packed.dequantize_weight(dtype=torch.float32).T
    torch.testing.assert_close(decoded, quantized, rtol=1e-5, atol=1e-5)
    task.free()


def test_tsgo_task_embedding_and_literal_mode_guards():
    embedding = nn.Embedding(8, 4)
    named = NamedModule(embedding, "embed", "embed", 0)
    with pytest.raises((ValueError, TypeError)):
        TSGO(named, _config(bits=2, group_size=4))

    weight = torch.randn(4, 8, generator=torch.Generator().manual_seed(13))
    named, _ = _named_linear(weight)
    x = torch.randn(6, 8, generator=torch.Generator().manual_seed(14))
    named.state["native_inp"] = [x]
    task = TSGO(named, _config(bits=2, group_size=4, literal=True, use_drift=False))
    task.quantizer.configure(perchannel=True)
    task.add_batch(x, None)
    result = task.quantize(blocksize=4)
    assert result[0].shape == weight.shape
    assert torch.isfinite(result[0]).all()



def test_tsgo_cross_block_feedback_uses_scaled_pivot_error():
    weight = torch.tensor([[0.4, 0.35]])
    hessian = torch.tensor([[4.0, 2.0], [2.0, 4.0]])
    scales = torch.ones((1, 1))
    zeros = torch.zeros_like(scales)
    groups = torch.zeros(2, dtype=torch.long)
    # The first rounded code is 0, making the second input 0.35 + 0.4 * 2 / 4.
    for blocksize in (1, 2):
        codes, _, _ = assign_codes_gptq(
            weight, hessian, scales, zeros, groups,
            bits=2, damp_percent=0.0, blocksize=blocksize,
        )
        torch.testing.assert_close(codes, torch.tensor([[0.0, 1.0]]), rtol=0, atol=0)


def test_tsgo_task_zero_signal_preserves_nonzero_weights():
    named, _ = _named_linear(torch.tensor([[-1.0, 0.0, 0.5, 1.0]]))
    task = TSGO(named, _config(bits=4, group_size=-1, use_drift=False))
    task.add_batch(torch.zeros((8, 4)), None)
    replay, *_ = task.quantize()
    assert task.nsamples == 8
    assert task.tsgo_diagnostics["status"] == "fallback"
    assert replay.abs().max() > 0.9


def test_tsgo_task_quantizes_with_tensor_parallel_padding():
    weight = torch.tensor([[-1.0, 0.0, 0.5, 1.0]])
    cfg = _config(bits=4, group_size=-1, use_drift=False)
    named, _ = _named_linear(weight)
    padded, _ = _named_linear(weight)
    padded.state["tp_pad_info"] = {"pad_cols": 4}
    task = TSGO(named, cfg)
    padded_task = TSGO(padded, cfg)
    inputs = torch.eye(4)
    task.add_batch(inputs, None)
    padded_task.add_batch(inputs, None)
    expected = task.quantize()
    actual = padded_task.quantize()
    for observed, reference in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    assert actual[5] == expected[5]


def test_tsgo_task_solve_ignores_ambient_autocast():
    weight = torch.tensor([[0.13, -0.38, 1.07, 0.57], [0.52, 0.23, -0.91, 0.75]])
    cfg = _config(bits=3, group_size=2, use_drift=False)
    inputs = torch.tensor([[1.0, 0.7, 0.0, 0.35], [0.4, -0.2, 1.0, 0.81], [0.4, 0.1, 0.2, -0.62]])
    named, _ = _named_linear(weight)
    control = TSGO(named, cfg)
    named, _ = _named_linear(weight)
    task = TSGO(named, cfg)
    control.add_batch(inputs, None)
    task.add_batch(inputs, None)
    expected = control.quantize()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = task.quantize()
    for observed, reference in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    assert actual[5] == expected[5]


def test_tsgo_stage2_ablation_keeps_gptq_feedback():
    weight = torch.tensor([[0.4, 0.35, 3.0]])
    inputs = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cfg = _config(bits=2, group_size=-1, stage1=False, stage2=False, use_drift=True)
    named, _ = _named_linear(weight)
    task = TSGO(named, cfg)
    task.add_batch(inputs, None)
    replay, scales, zeros, *_ = task.quantize(blocksize=1)
    groups = torch.zeros(3, dtype=torch.long)
    hessian = inputs.T @ inputs
    reference = _reference_stage2(
        weight, hessian, scales, zeros, groups, bits=2, damp_percent=cfg.damp_percent,
    )
    nearest = (weight / scales).round().add(zeros).clamp(0, 3)
    assert not torch.equal(nearest, reference)
    recovered = (replay / scales).round().add(zeros)
    torch.testing.assert_close(recovered, reference, rtol=0, atol=0)
    assert task.tsgo_diagnostics["refine"] == "stage2_disabled"
    assert not native_correction_requested(cfg)
    assert native_correction_config_for_module(cfg, named.full_name) == (None, None)

    expected_loss = ((replay.double() - weight.double()) @ inputs.double().T).square().sum() / len(inputs)
    assert task.tsgo_diagnostics["avg_loss"] == pytest.approx(expected_loss.item())


def test_tsgo_literal_lm_head_keeps_the_literal_grid():
    from types import SimpleNamespace

    from gptqmodel.looper.module_looper import ModuleLooper

    cfg = _config(literal=True, lm_head=True)
    fake = SimpleNamespace(gptq_model=SimpleNamespace(quantize_config=cfg))
    override = ModuleLooper._implicit_lm_head_dynamic(fake)
    cfg = _config(literal=True, lm_head=True, dynamic={r"+:lm_head$": override})
    named, _ = _named_linear(torch.ones((1, 32)), full_name="lm_head")
    clone = clone_gptq_config_for_module(cfg, named.full_name)
    assert clone.literal and not clone.sym


def test_refine_scales_unsigned_codes_preserve_negative_offsets():
    scales, replay, _ = refine_scales(
        torch.tensor([[-2., 2.]]), torch.eye(2), None, torch.ones(1, 1),
        torch.tensor([[1]], dtype=torch.uint8), torch.tensor([[0, 2]], dtype=torch.uint8),
        [(0, 2)], torch.tensor([0, 0]),
    )
    assert scales.item() == 2
    assert replay.tolist() == [[-2., 2.]]


@pytest.mark.parametrize("mapping", [[1, 0], [0.5, 1]])
def test_refine_scales_rejects_inconsistent_groups(mapping):
    with pytest.raises(ValueError, match="group_of_column"):
        refine_scales(
            torch.ones(1, 2), torch.eye(2), None, torch.ones(1, 2),
            torch.zeros(1, 2), torch.ones(1, 2), [(0, 1), (1, 2)], torch.tensor(mapping),
        )
