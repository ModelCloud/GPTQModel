# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ADMM-Q weight quantizer: config surface, grid properties and Torch oracle.

The quality oracle recomputes ``0.5 * Tr(dW H dW^T)`` directly from the returned
weights, so it is independent of the solver's internal bookkeeping.
"""

import math
import weakref
from dataclasses import replace
from time import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module
from gptqmodel.quantization import admmq as admmq_mod
from gptqmodel.quantization.admmq import (
    ADMMQ,
    _Grid,
    admm_penalty_schedule,
    admm_rho_at,
    admmq_diagnostics_alert,
    pairswap_delta,
    projection_objective,
    refresh_accepts,
    summarize_admmq_diagnostics,
)
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    ADMMQConfig,
    FOEMConfig,
    GPTAQConfig,
    GSQConfig,
    MSEConfig,
    QuantizeConfig,
    resolve_quant_format,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.quantizer import FitLimits, Quantizer


IN_FEATURES = 16
OUT_FEATURES = 8
CALIBRATION_SAMPLES = 64


def _make_layer(weight: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
    layer.weight.data.copy_(weight)
    return layer.eval()


def _calibration() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1234)
    x = torch.randn(CALIBRATION_SAMPLES, IN_FEATURES, generator=generator)
    # Channel outliers make the Hessian ill-conditioned; this is the regime the
    # paper's diagonal preconditioning targets.
    x[:, 0] *= 40.0
    x[:, 3] *= 8.0
    return x


def _run_solver(cls, layer, qcfg, x):
    solver = cls(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    return solver, solver.quantize()


def _damped_hessian(x: torch.Tensor, damp: float) -> torch.Tensor:
    h = x.t() @ x
    return h + damp * torch.diagonal(h).mean() * torch.eye(h.shape[0], dtype=h.dtype, device=h.device)


def _reconstruction_error(weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor) -> float:
    delta = weight - quantized
    return float(0.5 * torch.sum(delta * (delta @ hessian)))


def _reconstruction_error_rows(weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
    delta = weight - quantized
    return 0.5 * torch.sum(delta * (delta @ hessian), dim=1)


def _rtn_baseline(weight: torch.Tensor, qcfg) -> torch.Tensor:
    quantizer = Quantizer(qcfg=qcfg)
    quantizer.configure(perchannel=True)
    quantizer.find_params(weight, weight=True)
    return quantizer.quantize(weight)


def _rtn_grid_projection(weight: torch.Tensor, qcfg, module: nn.Module) -> torch.Tensor:
    """Independent per-group RTN projection for the solver's fallback path."""

    quantizer = Quantizer(qcfg=qcfg)
    quantizer.configure(perchannel=True)
    group_size = qcfg.group_size
    if group_size is None or int(group_size) <= 0:
        ranges = [(0, weight.shape[1])]
    else:
        ranges = [
            (start, min(start + int(group_size), weight.shape[1]))
            for start in range(0, weight.shape[1], int(group_size))
        ]
    limits = FitLimits.for_module(module)
    projected = torch.empty_like(weight)
    for start, end in ranges:
        quantizer.fit_weight(weight[:, start:end], limits)
        projected[:, start:end] = quantizer.quantize(weight[:, start:end])
    return projected


# ---------------------------------------------------------------------------
# Config surface
# ---------------------------------------------------------------------------


def test_admmq_method_metadata_and_export():
    assert METHOD.ADMMQ.value == "admmq"
    assert METHOD_SUPPORTED_BITS[METHOD.ADMMQ] == (3, 4, 5, 6, 7, 8)
    assert QUANT_METHOD_FORMAT_MAPPING[METHOD.ADMMQ] == {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    }
    assert resolve_quant_format(FORMAT.GPTQ, METHOD.ADMMQ) == FORMAT.GPTQ
    assert resolve_quant_format(FORMAT.GPTQ_P, METHOD.ADMMQ) == FORMAT.GPTQ_P


def test_admmq_two_bit_is_rejected():
    with pytest.raises(ValueError, match="supported bit widths"):
        ADMMQConfig(bits=2, group_size=128)

    with pytest.raises(ValueError, match="supported bit widths"):
        QuantizeConfig(method="admmq", bits=2, group_size=128)


def test_admmq_dynamic_two_bit_is_rejected():
    with pytest.raises(ValueError, match="supported bit widths"):
        ADMMQConfig(bits=4, group_size=128, dynamic={"down_proj": {"bits": 2}})


def test_admmq_three_bit_is_accepted():
    assert ADMMQConfig(bits=3, group_size=128).bits == 3


def test_admmq_config_defaults():
    cfg = ADMMQConfig()
    assert cfg.method == METHOD.ADMMQ
    assert cfg.format == FORMAT.GPTQ
    assert cfg.export_quant_method() == METHOD.GPTQ
    assert cfg.max_iter == 300
    assert cfg.rho == pytest.approx(0.1)
    assert cfg.rho_update == pytest.approx(1.1)
    assert cfg.adaptive_penalty is True
    assert cfg.update_iter == 3
    assert cfg.switch_iter == 30
    assert cfg.damp_percent == pytest.approx(0.01)
    assert isinstance(cfg.mse, MSEConfig)
    assert cfg.mse.norm == pytest.approx(0.0)
    assert cfg.pairswap_mode == "always"
    assert cfg.static_groups is False
    assert cfg.act_group_aware is False
    assert cfg.grid_search == "fallback"


def test_admmq_grid_search_config_roundtrip_and_validation():
    cfg = ADMMQConfig(bits=4, group_size=128, grid_search="off")
    assert cfg.grid_search == "off"

    payload = cfg.to_dict()
    assert payload["meta"]["grid_search"] == "off"
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, ADMMQConfig)
    assert restored.grid_search == "off"

    with pytest.raises((TypeError, ValueError), match="grid_search"):
        ADMMQConfig(bits=4, group_size=128, grid_search="sometimes")


@pytest.mark.parametrize("policy", ["off", "bad", True])
def test_admmq_dynamic_grid_search_validates_and_applies(policy):
    dynamic = {"proj": {"grid_search": policy}}
    if policy != "off":
        with pytest.raises(ValueError, match=r"dynamic\['proj'\]\.grid_search"):
            ADMMQConfig(dynamic=dynamic)
        return

    cfg = ADMMQConfig(grid_search="always", dynamic=dynamic)
    restored = QuantizeConfig.from_quant_config(cfg.to_dict())
    layer_config = clone_gptq_config_for_module(restored, "proj")
    assert layer_config.grid_search == "off"
    assert restored.grid_search == "always"


@pytest.mark.parametrize(
    ("bits", "expected"),
    [(3, 2.0), (4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0), (8, 0.0)],
)
def test_admmq_mse_default_follows_bit_width(bits, expected):
    cfg = ADMMQConfig(bits=bits)
    assert cfg.mse.norm == pytest.approx(expected)


@pytest.mark.parametrize("value", [0, 0.0, {"norm": 0.0}, MSEConfig(), MSEConfig(norm=0.0)])
def test_admmq_explicit_mse_disable_wins_at_low_bits(value):
    assert ADMMQConfig(bits=3, mse=value).mse.norm == pytest.approx(0.0)


def test_admmq_explicit_mse_enable_wins_at_four_bits():
    assert ADMMQConfig(bits=4, mse=MSEConfig(norm=1.5)).mse.norm == pytest.approx(1.5)
    assert ADMMQConfig(bits=4, mse=2.0).mse.norm == pytest.approx(2.0)


def test_admmq_bit_adaptive_mse_survives_factory_and_roundtrip():
    factory = QuantizeConfig(method="admmq", bits=3, group_size=128)
    assert isinstance(factory, ADMMQConfig)
    assert factory.mse.norm == pytest.approx(2.0)

    payload = ADMMQConfig(bits=3, group_size=128).to_dict()
    assert payload["meta"]["mse"]["norm"] == pytest.approx(2.0)
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, ADMMQConfig)
    assert restored.mse.norm == pytest.approx(2.0)

    off_payload = ADMMQConfig(bits=3, group_size=128, mse=0.0).to_dict()
    assert off_payload["meta"]["mse"]["norm"] == pytest.approx(0.0)
    restored_off = QuantizeConfig.from_quant_config(off_payload)
    assert restored_off.mse.norm == pytest.approx(0.0)


def test_admmq_three_bit_default_uses_the_mse_grid():
    torch.manual_seed(0)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()

    def solve(mse, grid_search):
        layer = _make_layer(weight)
        cfg = ADMMQConfig(
            bits=3,
            group_size=-1,
            sym=True,
            max_iter=40,
            pairswap_mode="off",
            offload=OffloadConfig(enabled=False),
            mse=mse,
            grid_search=grid_search,
        )
        _, result = _run_solver(ADMMQ, layer, cfg, x)
        return result

    # Isolate the bit-adaptive `mse` default from the grid selector, which
    # intentionally compares both standard grids when it is enabled.
    default = solve(None, grid_search="off")
    disabled = solve(0.0, grid_search="off")
    enabled = solve(MSEConfig(norm=2.0), grid_search="off")

    assert torch.equal(default[0], enabled[0])
    assert torch.equal(default[1], enabled[1])
    assert not torch.equal(default[0], disabled[0])


def test_admmq_config_roundtrip_keeps_method_and_export_split():
    cfg = ADMMQConfig(
        bits=3,
        group_size=32,
        sym=False,
        max_iter=77,
        rho=0.05,
        rho_update=1.2,
        adaptive_penalty=False,
        update_iter=5,
        switch_iter=11,
        pairswap_mode="off",
        pairswap_rounds=2,
        damp_percent=0.02,
        mse=MSEConfig(norm=1.0),
    )
    payload = cfg.to_dict()
    assert payload["method"] == "admmq"
    assert payload["quant_method"] == "gptq"
    assert payload["format"] == "gptq"
    assert payload["meta"]["max_iter"] == 77
    assert payload["meta"]["pairswap_mode"] == "off"
    assert payload["meta"]["adaptive_penalty"] is False

    rebuilt = QuantizeConfig.from_quant_config(payload)
    assert isinstance(rebuilt, ADMMQConfig)
    for name in (
        "bits",
        "group_size",
        "sym",
        "max_iter",
        "rho",
        "rho_update",
        "adaptive_penalty",
        "update_iter",
        "switch_iter",
        "pairswap_mode",
        "pairswap_rounds",
        "damp_percent",
    ):
        assert getattr(rebuilt, name) == getattr(cfg, name), name
    assert rebuilt.mse.norm == pytest.approx(1.0)
    assert rebuilt.export_quant_method() == METHOD.GPTQ


def test_admmq_applies_one_damp_pass_and_rejects_the_recovery_grid():
    """`damp_auto_increment` drives GPTQ's damp-recovery grid, which ADMM-Q
    never runs: the solver damps once with `damp_percent`. Accepting a
    non-zero value would persist a setting that changed no weight (#5583).
    """

    assert ADMMQConfig().damp_auto_increment == 0.0
    assert ADMMQConfig(bits=4, group_size=128, damp_auto_increment=0.0).damp_auto_increment == 0.0
    # An explicit `None` resolves to the ADMM-Q default, not GPTQ's 0.01.
    assert ADMMQConfig(bits=4, group_size=128, damp_auto_increment=None).damp_auto_increment == 0.0
    for value in (0.01, 0.25, 1.0):
        with pytest.raises(ValueError) as excinfo:
            ADMMQConfig(bits=4, group_size=128, damp_auto_increment=value)
        message = str(excinfo.value)
        assert "`damp_auto_increment`" in message, message
        assert "is not applied by the ADMMQ quantizer" in message, message

    # A fresh factory call is construction too, so it must refuse the option
    # like the concrete class instead of silently dropping it (#6171). Only a
    # serialized checkpoint payload takes the lenient load path.
    with pytest.raises(ValueError) as excinfo:
        QuantizeConfig(method="admmq", bits=4, group_size=128, damp_auto_increment=0.01)
    assert "`damp_auto_increment`" in str(excinfo.value)


def test_admmq_rejects_dynamic_damp_auto_increment():
    with pytest.raises(ValueError) as excinfo:
        ADMMQConfig(bits=4, group_size=128, dynamic={"down_proj": {"damp_auto_increment": 0.01}})
    message = str(excinfo.value)
    assert "dynamic['down_proj'].damp_auto_increment" in message, message
    assert "is not applied by the" in message, message

    # Zero is the value ADMM-Q actually applies, so a zero rule is harmless.
    config = ADMMQConfig(bits=4, group_size=128, dynamic={"down_proj": {"damp_auto_increment": 0.0}})
    assert config.dynamic["down_proj"]["damp_auto_increment"] == 0.0


def test_pre_fix_admmq_checkpoint_drops_the_damp_recovery_grid():
    """A checkpoint written before the rejection still loads with its weights.

    The solver never read the field, so the stored tensors are unchanged; the
    restored config must stop claiming the option and re-save without it.
    """

    payload = ADMMQConfig(bits=4, group_size=128).to_dict()
    payload["damp_auto_increment"] = 0.01
    payload["meta"]["damp_auto_increment"] = 0.01
    payload["dynamic"] = {"down_proj": {"damp_auto_increment": 0.01}}

    for restored in (
        QuantizeConfig.from_quant_config(payload),
    ):
        assert isinstance(restored, ADMMQConfig)
        assert restored.damp_auto_increment == 0.0
        assert restored.dynamic == {"down_proj": {}}
        resaved = restored.to_dict()
        assert resaved["meta"].get("damp_auto_increment") == 0.0
        assert "damp_auto_increment" not in resaved["dynamic"]["down_proj"]


def test_pre_fix_admmq_checkpoint_defaults_adaptive_penalty_on():
    payload = ADMMQConfig(bits=4, group_size=128).to_dict()
    payload["meta"].pop("adaptive_penalty")
    payload.pop("adaptive_penalty", None)

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, ADMMQConfig)
    assert restored.adaptive_penalty is True


def test_gptq_keeps_the_damp_recovery_grid_it_applies():
    """Control: GPTQ does run the recovery grid, so its value must survive."""

    config = QuantizeConfig(bits=4, group_size=128, damp_auto_increment=0.25)
    assert config.damp_auto_increment == pytest.approx(0.25)

    payload = config.to_dict()
    payload["damp_auto_increment"] = 0.25
    payload["meta"]["damp_auto_increment"] = 0.25
    restored = QuantizeConfig.from_quant_config(payload)
    assert restored.damp_auto_increment == pytest.approx(0.25)


def test_admmq_config_planar_bits_select_gptq_p():
    cfg = ADMMQConfig(bits=6)
    assert cfg.format == FORMAT.GPTQ_P
    cfg = ADMMQConfig(bits=4, dynamic={"model.layers.0.mlp": {"bits": 5}})
    assert cfg.format == FORMAT.GPTQ_P


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mock_quantization": True},
        {"gptaq": GPTAQConfig()},
        {"foem": FOEMConfig()},
        {"gsq": GSQConfig(enabled=True)},
        {"static_groups": True},
        {"act_group_aware": True},
        {"max_iter": 0},
        {"rho": 0.0},
        {"rho_update": 1.0},
        {"adaptive_penalty": "yes"},
        {"update_iter": 0},
        {"switch_iter": -1},
        {"stagnation_window": 1},
        {"stagnation_tol": -1.0},
        {"refresh_accept_rel": -1.0},
        {"pairswap_mode": "sometimes"},
        {"pairswap_rounds": -1},
        {"pairswap_pairs": 0},
        {"pairswap_batch": 0},
    ],
)
def test_admmq_config_rejects_unsupported_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ADMMQConfig(**kwargs)


@pytest.mark.parametrize("g2ptq", [True, {}])
def test_admmq_rejects_g2ptq(g2ptq):
    with pytest.raises(ValueError, match="g2ptq"):
        ADMMQConfig(g2ptq=g2ptq)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("activation", "w4afp8"),
        ("mock_quantization", True),
        ("gptaq", {}),
        ("foem", {}),
        ("g2ptq", True),
        ("g2ptq", {}),
        ("gsq", {"enabled": True}),
        ("gsq_training", {"enabled": True}),
        ("static_groups", True),
        ("act_group_aware", True),
    ],
)
def test_admmq_rejects_incompatible_dynamic_options(option, value):
    with pytest.raises(ValueError, match=rf"dynamic.*{option}"):
        ADMMQConfig(dynamic={"down_proj": {option: value}})


def test_admmq_rejects_a_non_boolean_dynamic_adaptive_penalty():
    with pytest.raises(TypeError, match=r"dynamic\['down_proj'\]\.adaptive_penalty.*bool"):
        ADMMQConfig(dynamic={"down_proj": {"adaptive_penalty": "off"}})


def test_admmq_keeps_supported_dynamic_options():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = ADMMQConfig(g2ptq=False, dynamic={"down_proj": {
        "desc_act": True, "max_iter": 17, "pairswap_mode": "off", "gsq": {"enabled": False},
        "g2ptq": False, "adaptive_penalty": False,
    }})
    resolved = clone_gptq_config_for_module(config, "down_proj")
    assert resolved.method is METHOD.ADMMQ
    assert resolved.desc_act is True
    assert resolved.max_iter == 17
    assert resolved.pairswap_mode == "off"
    assert resolved.adaptive_penalty is False
    assert resolved.g2ptq is None


def test_admmq_config_rejects_activation_stream():
    with pytest.raises(ValueError, match="activation"):
        ADMMQConfig(bits=4, group_size=128, sym=True, activation="w4afp8")


def test_admmq_packing_and_run_plan_reuse_the_gptq_contract():
    from gptqmodel.models.quantization_run_plan import _CALIBRATED_PRIMARY, ProcessorStep
    from gptqmodel.utils.packing import _normalize_method

    # The checkpoint is a GPTQ artifact: packing must not look for an ADMM-Q
    # kernel family, and the run plan must use the GPTQ calibration processor.
    assert _normalize_method("admmq") == METHOD.GPTQ
    assert _normalize_method(METHOD.ADMMQ) == METHOD.GPTQ
    assert _CALIBRATED_PRIMARY[METHOD.ADMMQ] == ProcessorStep.GPTQ


# ---------------------------------------------------------------------------
# Pure algorithm helpers
# ---------------------------------------------------------------------------


def test_admm_rho_schedule_follows_growth_factor():
    assert admm_rho_at(0, 0.1, 1.1, 3) == pytest.approx(0.1)
    assert admm_rho_at(2, 0.1, 1.1, 3) == pytest.approx(0.1)
    assert admm_rho_at(3, 0.1, 1.1, 3) == pytest.approx(0.11)
    assert admm_rho_at(30, 0.1, 1.1, 3) == pytest.approx(0.1 * 1.1**10)
    # The penalty is capped so a long run cannot overflow.
    assert admm_rho_at(10**6, 0.1, 1.1, 3) == pytest.approx(1e6)


@pytest.mark.parametrize(
    ("iteration", "rho", "growth", "expected"),
    [
        (10, 0.1, 1e100, 1e6),
        (6000, 0.1, 1.0001, 0.1 * 1.0001**6000),
        (2, 1e-308, 1e155, 100.0),
    ],
)
def test_admm_rho_schedule_saturates_only_after_reaching_cap(iteration, rho, growth, expected):
    assert admm_rho_at(iteration, rho, growth, 1) == pytest.approx(expected, rel=1e-12)


def test_admm_penalty_schedule_uses_the_paper_thresholds():
    assert admm_penalty_schedule(5e4, 0.1, 1.1) == (0.1, 1.1)
    assert admm_penalty_schedule(math.nextafter(5e4, math.inf), 0.1, 1.1) == (0.05, 1.05)
    assert admm_penalty_schedule(3e5, 0.1, 1.1) == (0.05, 1.05)
    assert admm_penalty_schedule(math.nextafter(3e5, math.inf), 0.1, 1.1) == (0.01, 1.05)
    assert admm_penalty_schedule(math.inf, 0.1, 1.1) == (0.01, 1.05)
    assert admm_penalty_schedule(1e9, 0.1, 1.1, enabled=False) == (0.1, 1.1)


def test_refresh_accepts_only_strict_improvement():
    assert refresh_accepts(new=9.0, old=10.0, rel_margin=0.0) is True
    assert refresh_accepts(new=10.0, old=10.0, rel_margin=0.0) is False
    assert refresh_accepts(new=10.5, old=10.0, rel_margin=0.0) is False
    assert refresh_accepts(new=9.9, old=10.0, rel_margin=0.02) is False
    assert refresh_accepts(new=9.7, old=10.0, rel_margin=0.02) is True


def test_pairswap_delta_matches_bruteforce_objective_change():
    torch.manual_seed(7)
    columns = 4
    rows = 3
    basis = torch.randn(columns, columns)
    hessian = basis @ basis.t() + 0.1 * torch.eye(columns)
    weight = torch.randn(rows, columns)
    scale = torch.tensor([[0.25], [0.5], [0.125]])
    codes = torch.randint(0, 16, (rows, columns))
    quantized = (codes - 8) * scale

    first, second = 0, 2
    gradient = (weight - quantized) @ hessian
    deltas = pairswap_delta(
        gradient[:, first],
        gradient[:, second],
        hessian[first, first],
        hessian[second, second],
        hessian[first, second],
        scale[:, 0],
        scale[:, 0],
    )

    base = _reconstruction_error_rows(weight, quantized, hessian)
    combos = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    for delta, (sign1, sign2) in zip(deltas, combos):
        moved = quantized.clone()
        moved[:, first] += sign1 * scale[:, 0]
        moved[:, second] += sign2 * scale[:, 0]
        expected = _reconstruction_error_rows(weight, moved, hessian) - base
        assert torch.allclose(delta, expected, atol=1e-5, rtol=1e-4), (sign1, sign2)


def test_pairswap_reconstructs_exact_grid_values_from_selected_codes():
    scale = torch.tensor([[0.1], [0.1]])
    weight = torch.tensor([[0.72, 0.72], [0.6, 0.6]])
    hessian = torch.tensor([[1.0, 0.25], [0.25, 1.0]])
    initial = torch.full((2, 2), 6.0) * scale
    solver = ADMMQ(_make_layer(weight), qcfg=ADMMQConfig(
        bits=3, group_size=-1, sym=False, pairswap_rounds=1, pairswap_batch=1,
    ))
    grid = _Grid(0, 2, scale, torch.zeros_like(scale), None, None, 7)

    actual, flips = solver._pairswap(weight, initial.clone(), hessian, [grid])
    expected = torch.tensor([[7.0, 7.0], [6.0, 6.0]]) * scale
    assert flips == 1
    assert _reconstruction_error(weight, actual, hessian) < _reconstruction_error(weight, initial, hessian)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _pairswap_reference(solver, weight, quantized, hessian, grids):
    """Host-decision form of pair-swap, kept as an independent oracle.

    It draws one CPU permutation per batch, selects the pair on the host and
    counts flips on the host, matching the solver's original loop. The
    batched-transfer implementation must reproduce it exactly for one seed.
    """

    cfg = solver.qcfg
    device = quantized.device
    columns = solver.columns
    scale = torch.cat([grid.scale for grid in grids], dim=1)
    zero = torch.cat([grid.zero for grid in grids], dim=1)
    group_size = columns if int(cfg.group_size) <= 0 else int(cfg.group_size)
    group_of_column = torch.arange(columns, device=device) // group_size
    column_scale = scale[:, group_of_column]
    column_zero = zero[:, group_of_column]
    code_lo = torch.cat(
        [
            grid.code_lo.expand(-1, grid.end - grid.start)
            if grid.code_lo is not None
            else torch.zeros((quantized.shape[0], grid.end - grid.start), device=device, dtype=quantized.dtype)
            for grid in grids
        ],
        dim=1,
    )
    code_hi = torch.cat(
        [
            grid.code_hi.expand(-1, grid.end - grid.start)
            if grid.code_hi is not None
            else torch.full((quantized.shape[0], grid.end - grid.start), float(grid.maxq), device=device, dtype=quantized.dtype)
            for grid in grids
        ],
        dim=1,
    )
    code = torch.round(quantized / column_scale) + column_zero
    generator = torch.Generator(device="cpu").manual_seed(int(cfg.pairswap_seed))
    gradient = (weight - quantized) @ hessian
    pairs_per_batch = max(1, int(cfg.pairswap_pairs))
    batches_per_round = max(1, int(cfg.pairswap_batch))
    flips = 0

    for _ in range(int(cfg.pairswap_rounds)):
        applied_any = False
        for _ in range(batches_per_round):
            available = columns // 2
            if available < 1:
                break
            count = min(pairs_per_batch, available)
            order = torch.randperm(columns, generator=generator)[: 2 * count]
            pairs = order.reshape(count, 2).to(device)
            first = pairs[:, 0]
            second = pairs[:, 1]
            deltas = pairswap_delta(
                gradient[:, first],
                gradient[:, second],
                hessian[first, first].unsqueeze(0),
                hessian[second, second].unsqueeze(0),
                hessian[first, second].unsqueeze(0),
                column_scale[:, first],
                column_scale[:, second],
            )
            up_first = code[:, first] < code_hi[:, first]
            down_first = code[:, first] > code_lo[:, first]
            up_second = code[:, second] < code_hi[:, second]
            down_second = code[:, second] > code_lo[:, second]
            valid = (
                up_first & up_second,
                up_first & down_second,
                down_first & up_second,
                down_first & down_second,
            )
            zero_delta = torch.zeros_like(deltas[0])
            masked = [torch.where(ok, delta, zero_delta) for ok, delta in zip(valid, deltas)]
            best_delta, best_combo = torch.stack(masked, dim=0).min(dim=0)
            gain = (-best_delta).relu().sum(dim=0)
            chosen_pair = int(gain.argmax().item())
            if float(gain[chosen_pair]) <= 0.0:
                continue

            improving = best_delta[:, chosen_pair] < 0.0
            combo = best_combo[:, chosen_pair]
            sign_first = torch.where((combo == 0) | (combo == 1), 1.0, -1.0)
            sign_second = torch.where((combo == 0) | (combo == 2), 1.0, -1.0)
            first_column = int(first[chosen_pair].item())
            second_column = int(second[chosen_pair].item())
            code[:, first_column] += torch.where(improving, sign_first, 0.0)
            code[:, second_column] += torch.where(improving, sign_second, 0.0)
            new_first = column_scale[:, first_column] * (code[:, first_column] - column_zero[:, first_column])
            new_second = column_scale[:, second_column] * (code[:, second_column] - column_zero[:, second_column])
            shift_first = new_first - quantized[:, first_column]
            shift_second = new_second - quantized[:, second_column]
            quantized[:, first_column] = new_first
            quantized[:, second_column] = new_second
            gradient.addr_(shift_first, hessian[first_column], alpha=-1.0)
            gradient.addr_(shift_second, hessian[second_column], alpha=-1.0)
            flips += int(improving.sum().item())
            applied_any = True
        if not applied_any:
            break

    return quantized, flips


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pairswap_batched_pairs_match_host_decision_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(11)
    weight = (torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2).to(device)
    x = _calibration().to(device)
    hessian = _damped_hessian(x, 0.01)
    config = _small_config(
        group_size=-1,
        pairswap_mode="always",
        pairswap_rounds=3,
        pairswap_batch=4,
        pairswap_pairs=3,
        pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    grids = solver._fit_grids(weight)
    initial = solver._project(weight, grids)

    expected, expected_flips = _pairswap_reference(solver, weight, initial.clone(), hessian, grids)
    with torch.device(device):
        actual, flips = solver._pairswap(weight, initial.clone(), hessian, grids)

    assert flips == expected_flips
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pairswap_compact_grids_preserve_codes_and_tail(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    rows, columns = 8, 34
    weight = torch.empty(rows, columns, device=device)
    initial = torch.empty_like(weight)
    hessian = torch.eye(columns, device=device)
    hessian.diagonal(1).fill_(0.125)
    hessian.diagonal(-1).fill_(0.125)
    grids = []
    for group, start in enumerate(range(0, columns, 16)):
        stop = min(start + 16, columns)
        scale = (torch.arange(1, rows + 1, device=device).float().unsqueeze(1) + group) / 64
        zero = torch.full_like(scale, 5.0 + group)
        lower = torch.full_like(scale, 7.0) if group else None
        upper = torch.full_like(scale, 7.0) if stop == columns else None
        grids.append(_Grid(start, stop, scale, zero, lower, upper, 15))
        initial[:, start:stop] = scale * (7.0 - zero)
        weight[:, start:stop] = initial[:, start:stop] + scale * 0.875
    solver = ADMMQ(nn.Linear(columns, rows, bias=False, device=device), qcfg=_small_config(
        group_size=16, pairswap_mode="always", pairswap_rounds=3,
        pairswap_batch=4, pairswap_pairs=6, pairswap_seed=11,
    ))

    expected, expected_flips = _pairswap_reference(solver, weight, initial.clone(), hessian, grids)
    actual, flips = solver._pairswap(weight, initial.clone(), hessian, grids)

    assert flips == expected_flips > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[:, -2:], initial[:, -2:], rtol=0, atol=0)


def test_pairswap_workspace_keeps_group_metadata_compact():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    width = 1024
    module = nn.Linear(width, width, bias=False, device="cuda")
    solver = ADMMQ(module, qcfg=_small_config(
        group_size=128, pairswap_mode="always", pairswap_rounds=1,
        pairswap_batch=4, pairswap_pairs=8,
    ))
    with torch.no_grad():
        hessian = torch.eye(width, device="cuda")
        weight = module.weight.detach()
        grids = solver._fit_grids(weight)
        initial = solver._project(weight, grids)
        # BLAS workspaces come from the caching allocator and dominate the
        # peak on ROCm. Keep them out of the measurement so it reflects only
        # PairSwap's own tensor storage.
        workspace_sizes = (
            torch.backends.cuda.cublas_workspace_size(),
            torch.backends.cuda.cublaslt_workspace_size(),
        )
        try:
            torch.backends.cuda.cublas_workspace_size(0)
            torch.backends.cuda.cublaslt_workspace_size(0)
            # Warm up operator allocations before measuring live tensor storage.
            solver._pairswap(weight, initial, hessian, grids)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(weight.device)
            before = torch.cuda.memory_allocated(weight.device)
            actual, flips = solver._pairswap(weight, initial, hessian, grids)
            peak = torch.cuda.max_memory_allocated(weight.device) - before
        finally:
            torch.backends.cuda.cublas_workspace_size(workspace_sizes[0])
            torch.backends.cuda.cublaslt_workspace_size(workspace_sizes[1])

    assert flips == 0 and actual is initial
    assert peak < 6 * initial.nbytes


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pairswap_chunked_scoring_matches_host_decision_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(5)
    rows, columns = 8, 192
    weight = torch.randn(rows, columns, device=device) * 0.2
    x = torch.randn(64, columns, device=device)
    x[:, 0] *= 20.0
    hessian = _damped_hessian(x, 0.01)
    config = _small_config(
        group_size=16,
        pairswap_mode="always",
        pairswap_rounds=2,
        pairswap_batch=2,
        pairswap_pairs=100,
        pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    grids = solver._fit_grids(weight)
    initial = solver._project(weight, grids)

    expected, expected_flips = _pairswap_reference(solver, weight, initial.clone(), hessian, grids)
    actual, flips = solver._pairswap(weight, initial.clone(), hessian, grids)

    assert flips == expected_flips > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pairswap_chunked_scoring_preserves_ties(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    rows, columns = 1, 200
    weight = torch.full((rows, columns), 0.75, device=device)
    initial = torch.zeros_like(weight)
    hessian = torch.eye(columns, device=device)
    scale = torch.ones((rows, 1), device=device)
    grid = _Grid(0, columns, scale, torch.zeros_like(scale), None, None, 7)
    config = _small_config(
        group_size=-1,
        pairswap_mode="always",
        pairswap_rounds=1,
        pairswap_batch=1,
        pairswap_pairs=100,
        pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    expected, expected_flips = _pairswap_reference(solver, weight, initial.clone(), hessian, [grid])
    actual, flips = solver._pairswap(weight, initial.clone(), hessian.clone(), [grid])

    assert flips == expected_flips == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
def test_pairswap_workspace_bounds_large_pair_batches():
    width = 1024
    pairs = width // 2
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    module = nn.Linear(width, width, bias=False, device=device)
    solver = ADMMQ(
        module,
        qcfg=_small_config(
            group_size=128,
            pairswap_mode="always",
            pairswap_rounds=1,
            pairswap_batch=1,
            pairswap_pairs=pairs,
            pairswap_seed=17,
        ),
    )
    with torch.no_grad():
        weight = module.weight.detach()
        basis = torch.randn(width, width, device=device) * 0.1
        hessian = torch.eye(width, device=device) + basis.t() @ basis
        grids = solver._fit_grids(weight)
        initial = solver._project(weight, grids)
        workspace_sizes = (
            torch.backends.cuda.cublas_workspace_size(),
            torch.backends.cuda.cublaslt_workspace_size(),
        )
        try:
            torch.backends.cuda.cublas_workspace_size(0)
            torch.backends.cuda.cublaslt_workspace_size(0)
            solver._pairswap(weight, initial.clone(), hessian.clone(), grids)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            actual, flips = solver._pairswap(weight, initial.clone(), hessian.clone(), grids)
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device) - before
        finally:
            torch.backends.cuda.cublas_workspace_size(workspace_sizes[0])
            torch.backends.cuda.cublaslt_workspace_size(workspace_sizes[1])

    assert flips > 0
    assert peak < 8 * initial.nbytes


class _MaxSubNumel(TorchDispatchMode):
    """Largest elementwise-subtraction output produced inside the block."""

    def __init__(self):
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if str(func) == "aten.sub.Tensor":
            items = result if isinstance(result, (tuple, list)) else [result]
            for item in items:
                if isinstance(item, torch.Tensor):
                    self.max_numel = max(self.max_numel, item.numel())
        return result


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pairswap_gradient_residual_is_chunked(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    # Shrink the row budget so a tiny fixture exercises multiple residual
    # chunks; the unmodified path still computes one full residual plane.
    monkeypatch.setattr(admmq_mod, "_WORK_CHUNK_BYTES", 1024)
    torch.manual_seed(17)
    rows, columns = 64, 32
    weight = (torch.randn(rows, columns) * 0.2).to(device)
    x = torch.randn(16, columns, device=device)
    x[:, 0] *= 8.0
    hessian = _damped_hessian(x, 0.01)
    config = _small_config(
        group_size=16,
        pairswap_mode="always",
        pairswap_rounds=1,
        pairswap_batch=1,
        pairswap_pairs=2,
        pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    grids = solver._fit_grids(weight)
    initial = solver._project(weight, grids)

    probe = _MaxSubNumel()
    with probe:
        actual, flips = solver._pairswap(weight, initial.clone(), hessian, grids)

    # 1024 bytes / (32 columns * 4 bytes) = 8 rows per residual chunk.
    assert probe.max_numel <= 8 * columns, (
        f"PairSwap gradient residual reached {probe.max_numel} elements"
    )
    assert probe.max_numel < rows * columns

    expected, expected_flips = _pairswap_reference(
        solver, weight, initial.clone(), hessian, grids
    )
    assert flips == expected_flips
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("improves", [False, True], ids=["no-gain", "tied-gains"])
def test_pairswap_bounds_host_reads_per_batch(device, improves):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    # Every pair has the same gain. With a positive gain, only the first
    # pair in the seeded order should move, and only once per output row.
    weight = torch.full((1, 4), 0.75 if improves else 0.0, device=device)
    initial = torch.zeros_like(weight)
    hessian = torch.eye(4, device=device)
    scale = torch.ones((1, 1), device=device)
    grid = _Grid(0, 4, scale, torch.zeros_like(scale), None, None, 7)
    config = _small_config(
        group_size=-1,
        pairswap_mode="always",
        pairswap_rounds=1,
        pairswap_batch=1,
        pairswap_pairs=2,
        pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    expected = initial.clone()
    if improves:
        generator = torch.Generator(device="cpu").manual_seed(config.pairswap_seed)
        first_pair = torch.randperm(4, generator=generator, device="cpu")[:2].to(device)
        expected[:, first_pair] = 1.0

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual, flips = solver._pairswap(weight, initial, hessian, [grid])

    assert flips == int(improves)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The dispatcher also exposes the implicit scalar conversions made by
    # indexing a tensor with a 0-D tensor. A Python item() wrapper misses them.
    reads = sum(event.count for event in profile.key_averages() if event.key == "aten::_local_scalar_dense")
    assert reads == 2  # One round-activity read and one flip count per solve.


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pairswap_bounds_host_reads_per_round(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    # Every pair improves toward the target, so each batch applies and both
    # rounds run. Only the per-round activity check and the final flip count
    # may read a scalar from the device.
    weight = torch.full((1, 32), 3.5, device=device)
    initial = torch.zeros_like(weight)
    hessian = torch.eye(32, device=device)
    scale = torch.ones((1, 1), device=device)
    grid = _Grid(0, 32, scale, torch.zeros_like(scale), None, None, 7)
    config = _small_config(
        group_size=-1,
        pairswap_mode="always",
        pairswap_rounds=2,
        pairswap_batch=4,
        pairswap_pairs=2,
        pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    expected, expected_flips = _pairswap_reference(solver, weight, initial.clone(), hessian, [grid])

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual, flips = solver._pairswap(weight, initial.clone(), hessian, [grid])

    assert flips == expected_flips == 8
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    reads = sum(event.count for event in profile.key_averages() if event.key == "aten::_local_scalar_dense")
    assert reads == int(config.pairswap_rounds) + 1


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
def test_pairswap_applied_batch_has_no_extra_device_to_host_transfer():
    device = torch.device("cuda")
    weight = torch.full((1, 4), 0.75, device=device)
    initial = torch.zeros_like(weight)
    hessian = torch.eye(4, device=device)
    scale = torch.ones((1, 1), device=device)
    grid = _Grid(0, 4, scale, torch.zeros_like(scale), None, None, 7)
    config = _small_config(
        group_size=-1, pairswap_mode="always", pairswap_rounds=1,
        pairswap_batch=1, pairswap_pairs=2, pairswap_seed=17,
    )
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
    expected, expected_flips = _pairswap_reference(solver, weight, initial.clone(), hessian, [grid])
    solver._pairswap(weight, initial.clone(), hessian, [grid])
    initial = initial.clone()
    torch.cuda.synchronize()

    # Torch's CPU trace records the CUDA metadata copy even when the
    # full suite has already run other CUDA profilers in this process.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True,
    ) as trace:
        actual, flips = solver._pairswap(weight, initial, hessian, [grid])

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert flips == expected_flips == 1
    chosen_column_copies = [
        event for event in trace.events()
        if event.key == "aten::_to_copy" and event.input_shapes[0] in ([2], [3])
    ]
    assert not chosen_column_copies
    assert sum(event.key == "aten::_local_scalar_dense" for event in trace.events()) == 2


def test_projection_objective_is_squared_frobenius_norm():
    target = torch.tensor([[1.0, -2.0], [3.0, 0.5]])
    projected = torch.tensor([[1.5, -2.0], [2.0, 1.5]])
    assert projection_objective(target, projected) == pytest.approx(0.25 + 1.0 + 1.0)


# ---------------------------------------------------------------------------
# Solver properties
# ---------------------------------------------------------------------------


def _small_config(**overrides):
    base = {
        "bits": 3,
        "group_size": 4,
        "sym": False,
        "max_iter": 40,
        "switch_iter": 10,
        "pairswap_mode": "off",
        # Solver-mechanics fixtures run one grid so the refresh and failure
        # paths stay deterministic; the grid selector has dedicated tests.
        "grid_search": "off",
        # Solver-mechanics fixtures are tuned without the shrink grid; the
        # bit-adaptive default is covered separately.
        "mse": 0.0,
    }
    base.update(overrides)
    return ADMMQConfig(**base)


def _refresh_fixture():
    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(3, 8, generator=generator)
    x = torch.randn(24, 8, generator=generator)
    x[:, 1] += 2 * x[:, 0]
    x[:, 4] -= 2 * x[:, 2]
    config = _small_config(
        max_iter=10,
        rho=2.0,
        update_iter=1,
        switch_iter=2,
        stagnation_window=2,
        stagnation_tol=1.0,
        offload=OffloadConfig(enabled=False),
    )

    return weight, x, config


def test_admmq_early_stop_uses_refreshed_iterate():
    weight, x, config = _refresh_fixture()
    control, _ = _run_solver(ADMMQ, _make_layer(weight), replace(config, refresh_on_stagnation=False), x)
    capped, capped_result = _run_solver(ADMMQ, _make_layer(weight), replace(config, max_iter=2), x)
    solver, result = _run_solver(ADMMQ, _make_layer(weight), config, x)

    assert control.admmq_diagnostics["iterations"] == 2
    assert capped.admmq_diagnostics["refresh_accepted"]
    assert solver.admmq_diagnostics["refresh_accepted"]
    assert solver.admmq_diagnostics["iterations"] > 2
    hessian = _damped_hessian(x.double(), config.damp_percent)
    capped_error = _reconstruction_error(weight.double(), capped_result[0].double(), hessian)
    error = _reconstruction_error(weight.double(), result[0].double(), hessian)
    assert error < 0.9 * capped_error


def test_admmq_projection_stays_exactly_on_the_fitted_grid():
    torch.manual_seed(0)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    layer = _make_layer(weight)
    x = _calibration()

    solver, result = _run_solver(ADMMQ, layer, _small_config(), x)
    quantized, scale, zero, g_idx, duration, avg_loss, damp, samples = result

    assert quantized.shape == weight.shape
    assert samples == x.shape[0]
    assert damp == pytest.approx(0.01)
    assert math.isfinite(avg_loss)
    assert duration >= 0.0

    per_column_scale = scale[:, g_idx]
    per_column_zero = zero[:, g_idx]
    codes = torch.round(quantized / per_column_scale) + per_column_zero
    assert torch.allclose(codes, codes.round())
    assert torch.allclose(quantized, per_column_scale * (codes - per_column_zero))
    assert int(codes.min()) >= 0
    assert int(codes.max()) <= 2**3 - 1

    # The solver must not retain dense Hessian/workspace state after the solve.
    assert solver.H is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_admmq_objective_and_projection_reuse_buffers_bitwise(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(9)
    rows, columns = 6, 24
    weight = torch.randn(rows, columns, device=device) * 0.2
    quantized = torch.randn(rows, columns, device=device) * 0.2
    factor = torch.randn(columns, columns, device=device)
    hessian = factor.t() @ factor
    solver = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=_small_config())

    expected_objective = solver._objective(weight, quantized, hessian)
    delta_scratch = torch.empty_like(weight)
    product_scratch = torch.empty_like(weight)
    actual_objective = solver._objective(
        weight,
        quantized,
        hessian,
        scratch_delta=delta_scratch,
        scratch_product=product_scratch,
    )
    delta = weight - quantized
    product = (delta @ hessian) * delta
    assert torch.equal(actual_objective, expected_objective)
    assert torch.equal(delta_scratch, delta)
    assert torch.equal(product_scratch, product)

    # Independent FP64 oracle for the same reconstruction objective.
    delta64 = weight.double() - quantized.double()
    oracle = 0.5 * (delta64 * (delta64 @ hessian.double())).sum()
    torch.testing.assert_close(
        actual_objective.double(), oracle, rtol=1e-5, atol=1e-5
    )

    grids = solver._fit_grids(weight)
    expected_projection = solver._project(weight, grids)
    projection_scratch = torch.empty_like(weight)
    actual_projection = solver._project(weight, grids, out=projection_scratch)
    assert actual_projection is projection_scratch
    assert torch.equal(actual_projection, expected_projection)

    # Empty row boundaries keep the scratch shapes and return the neutral
    # objective without a special-case allocation.
    empty_weight = torch.empty((0, columns), device=device)
    empty_grid = _Grid(
        0,
        columns,
        torch.empty((0, 1), device=device),
        torch.empty((0, 1), device=device),
        None,
        None,
        7,
    )
    empty_out = torch.empty_like(empty_weight)
    empty_projection = solver._project(empty_weight, [empty_grid], out=empty_out)
    assert empty_projection is empty_out
    assert empty_projection.shape == (0, columns)
    empty_delta = torch.empty_like(empty_weight)
    empty_product = torch.empty_like(empty_weight)
    empty_objective = solver._objective(
        empty_weight,
        empty_weight,
        hessian,
        scratch_delta=empty_delta,
        scratch_product=empty_product,
    )
    assert empty_objective.item() == 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
def test_admmq_solve_workspace_is_bounded_by_row_chunks():
    width = 4096
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    weight = torch.randn(width, width, device=device) * 0.2
    basis = torch.randn(64, width, device=device)
    hessian = (torch.eye(width, device=device) + (basis.t() @ basis) / width).contiguous()
    module = nn.Linear(width, width, bias=False, device=device)
    config = _small_config(
        bits=4,
        group_size=128,
        max_iter=1,
        update_iter=1,
        switch_iter=0,
        early_stop_tol=0.0,
        pairswap_mode="off",
        grid_search="off",
        mse=0.0,
        refresh_on_stagnation=False,
    )
    solver = ADMMQ(module, qcfg=config)
    workspace_sizes = (
        torch.backends.cuda.cublas_workspace_size(),
        torch.backends.cuda.cublaslt_workspace_size(),
    )
    try:
        torch.backends.cuda.cublas_workspace_size(0)
        torch.backends.cuda.cublaslt_workspace_size(0)
        system = solver._prepare_admm_system(weight, hessian, eigh_durations=[])
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        quantized, _, _ = solver._admm_solve_with_norm(
            weight, hessian, 0.0, lambda: system
        )
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - before
    finally:
        torch.backends.cuda.cublas_workspace_size(workspace_sizes[0])
        torch.backends.cuda.cublaslt_workspace_size(workspace_sizes[1])

    assert bool(torch.isfinite(quantized).all())
    assert peak < 10 * weight.nbytes, (
        f"iteration workspace peak {peak / weight.nbytes:.2f} x matrix exceeded 10x"
    )


def test_admmq_grid_search_keeps_the_best_standard_start():
    """A rounding-level amax shift must not lock the solve into a worse basin.

    The fixture is a small deterministic layer whose amax grid lands in a
    local solution more than three times worse than the standard MSE grid.
    Running both standard starts and keeping the lower final objective must
    recover the MSE result instead of returning the amax one.
    """

    x = _calibration()
    generator = torch.Generator().manual_seed(107)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator) * 0.2

    def solve(grid_search):
        cfg = ADMMQConfig(
            bits=3,
            group_size=4,
            sym=False,
            max_iter=40,
            switch_iter=10,
            pairswap_mode="off",
            offload=OffloadConfig(enabled=False),
            mse=MSEConfig(norm=0.0),
            grid_search=grid_search,
        )
        solver, result = _run_solver(ADMMQ, _make_layer(weight), cfg, x)
        return solver, result

    amax_solver, amax_result = solve("off")
    guard_solver, guard_result = solve("always")
    amax = amax_solver.admmq_diagnostics
    guard = guard_solver.admmq_diagnostics

    assert amax["grid_candidates"] == [0.0]
    assert guard["grid_candidates"] == [0.0, 2.0]
    assert guard["grid_selected"] == 2.0
    assert guard["grid_mse_norm"] == 2.0
    assert guard["grid_final_objectives"][2.0] <= guard["grid_final_objectives"][0.0]
    assert guard["final_objective"] == pytest.approx(guard["grid_final_objectives"][2.0])
    assert guard["final_objective"] < amax["final_objective"] * 0.5
    assert guard["grid_selection_gain"] > 0.5
    assert not torch.equal(guard_result[0], amax_result[0])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("primary_norm", [0.0, 2.0])
def test_admmq_grid_search_preserves_zero_objectives_and_primary_ties(device, primary_norm):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    weight = torch.zeros(OUT_FEATURES, IN_FEATURES, device=device)
    config = _small_config(max_iter=2, grid_search="always", mse=primary_norm)

    solver, result = _run_solver(ADMMQ, _make_layer(weight).to(device), config, _calibration().to(device))

    torch.testing.assert_close(result[0], weight, rtol=0, atol=0)
    diagnostics = solver.admmq_diagnostics
    assert diagnostics["grid_final_objectives"] == {0.0: 0.0, 2.0: 0.0}
    assert diagnostics["grid_selected"] == primary_norm
    assert diagnostics["grid_selection_gain"] == 0.0


@pytest.mark.parametrize("primary_norm", [0.0, 2.0, 1.5])
def test_admmq_grid_search_preserves_mse_workspace_budget(monkeypatch, primary_norm):
    weight = torch.ones(OUT_FEATURES, IN_FEATURES)
    config = _small_config(
        max_iter=1, grid_search="always", mse=MSEConfig(norm=primary_norm, grid_budget=0)
    )
    budgets = set()
    fit_weight = Quantizer.fit_weight

    def record_budget(quantizer, weight, limits):
        budgets.add((quantizer.qcfg.mse.norm, quantizer.qcfg.mse.grid_budget))
        return fit_weight(quantizer, weight, limits)

    monkeypatch.setattr(Quantizer, "fit_weight", record_budget)
    _run_solver(ADMMQ, _make_layer(weight), config, _calibration())

    expected_norms = {0.0, 2.0} if primary_norm in (0.0, 2.0) else {primary_norm}
    assert budgets == {(norm, 0) for norm in expected_norms}
    assert config.mse.norm == primary_norm


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_admmq_grid_search_releases_failed_start_workspace(monkeypatch, retry_succeeds):
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=torch.Generator().manual_seed(107))
    x = _calibration()
    config = _small_config(max_iter=1, grid_search="fallback")
    _, expected = _run_solver(ADMMQ, _make_layer(weight), replace(config, mse=2.0, grid_search="off"), x)
    eigh = torch.linalg.eigh
    failed_matrix = None

    def fail_first_eigh(matrix):
        nonlocal failed_matrix
        if failed_matrix is None:
            failed_matrix = weakref.ref(matrix)
            raise torch._C._LinAlgError("injected primary factorization failure")
        assert failed_matrix() is None
        if not retry_succeeds:
            raise torch._C._LinAlgError("injected alternate factorization failure")
        return eigh(matrix)

    monkeypatch.setattr(torch.linalg, "eigh", fail_first_eigh)
    solver, actual = _run_solver(ADMMQ, _make_layer(weight), config, x)

    diagnostics = solver.admmq_diagnostics
    assert diagnostics["grid_candidates"] == [0.0, 2.0]
    assert diagnostics["grid_failed_starts"][0] == {"mse_norm": 0.0, "reason": "eigh_failure"}
    if retry_succeeds:
        assert diagnostics["grid_selected"] == 2.0
        assert summarize_admmq_diagnostics({"proj": diagnostics})["grid_selected_layers"] == ["proj"]
        for tensor, reference in zip(actual[:4], expected[:4]):
            torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
        assert actual[5] == pytest.approx(expected[5], rel=1e-6)
    else:
        assert diagnostics["grid_failed_starts"][1] == {"mse_norm": 2.0, "reason": "eigh_failure"}
        assert diagnostics["grid_final_objectives"] == {}
        assert diagnostics["fallback_reason"] == "eigh_failure"
        assert diagnostics["fallback_to_rtn"] is True
        torch.testing.assert_close(actual[0], _rtn_grid_projection(weight, config, solver.module), rtol=0, atol=0)


def test_admmq_grid_search_discards_non_finite_primary_objective(monkeypatch):
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=torch.Generator().manual_seed(107))
    x = _calibration()
    config = _small_config(max_iter=1, update_iter=2, grid_search="fallback")
    reference, expected = _run_solver(ADMMQ, _make_layer(weight), replace(config, mse=2.0, grid_search="off"), x)
    solver = ADMMQ(_make_layer(weight), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    objective = solver._objective
    # Inject overflow in both the primary grid's RTN baseline and final score.
    primary_scores = iter([float("nan"), float("nan")])

    def fail_primary_score(*args):
        value = next(primary_scores, None)
        return weight.new_tensor(value) if value is not None else objective(*args)

    monkeypatch.setattr(solver, "_objective", fail_primary_score)
    actual = solver.quantize()
    diagnostics = solver.admmq_diagnostics
    assert diagnostics["grid_selected"] == 2.0
    assert diagnostics["grid_final_objectives"] == {2.0: reference.admmq_diagnostics["final_objective"]}
    assert diagnostics["grid_failed_starts"] == [{"mse_norm": 0.0, "reason": "non_finite_loss"}]
    for tensor, reference_tensor in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(tensor, reference_tensor, rtol=0, atol=0)
    assert actual[5] == pytest.approx(expected[5], rel=1e-6)


def test_admmq_grid_search_can_keep_the_amax_start():
    """The selector is not an unconditional MSE switch."""

    x = _calibration()
    generator = torch.Generator().manual_seed(183)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator) * 0.2

    cfg = ADMMQConfig(
        bits=3,
        group_size=4,
        sym=False,
        max_iter=40,
        switch_iter=10,
        pairswap_mode="off",
        offload=OffloadConfig(enabled=False),
        mse=MSEConfig(norm=0.0),
        grid_search="always",
    )
    solver, _ = _run_solver(ADMMQ, _make_layer(weight), cfg, x)
    diagnostics = solver.admmq_diagnostics

    assert diagnostics["grid_candidates"] == [0.0, 2.0]
    assert diagnostics["grid_selected"] == 0.0
    assert diagnostics["grid_final_objectives"][0.0] <= diagnostics["grid_final_objectives"][2.0]
    assert diagnostics["grid_selection_gain"] == pytest.approx(0.0)


def test_admmq_grid_search_fallback_retries_a_stuck_start():
    """The default policy retries the alternate grid when the primary falls back."""

    x = _calibration()
    generator = torch.Generator().manual_seed(107)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator) * 0.2

    def solve(grid_search):
        cfg = ADMMQConfig(
            bits=3,
            group_size=4,
            sym=False,
            max_iter=40,
            switch_iter=10,
            pairswap_mode="off",
            offload=OffloadConfig(enabled=False),
            mse=MSEConfig(norm=0.0),
            grid_search=grid_search,
        )
        solver, result = _run_solver(ADMMQ, _make_layer(weight), cfg, x)
        return solver, result

    off_solver, off_result = solve("off")
    fallback_solver, fallback_result = solve("fallback")
    off = off_solver.admmq_diagnostics
    fallback = fallback_solver.admmq_diagnostics

    assert off["fallback_to_rtn"] is True
    assert fallback["grid_candidates"] == [0.0, 2.0]
    assert fallback["grid_selected"] == 2.0
    assert fallback["final_objective"] < off["final_objective"] * 0.5
    assert fallback["grid_selection_gain"] > 0.5
    assert not torch.equal(fallback_result[0], off_result[0])


def test_admmq_grid_search_fallback_leaves_a_healthy_start_alone():
    """The default policy does not spend a second solve on a healthy primary."""

    x = _calibration()
    generator = torch.Generator().manual_seed(183)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=generator) * 0.2

    cfg = ADMMQConfig(
        bits=3,
        group_size=4,
        sym=False,
        max_iter=40,
        switch_iter=10,
        pairswap_mode="off",
        offload=OffloadConfig(enabled=False),
        mse=MSEConfig(norm=0.0),
        grid_search="fallback",
    )
    solver, _ = _run_solver(ADMMQ, _make_layer(weight), cfg, x)
    diagnostics = solver.admmq_diagnostics

    assert diagnostics["fallback_to_rtn"] is False
    assert diagnostics["grid_candidates"] == [0.0]
    assert diagnostics["grid_selected"] == 0.0
    assert diagnostics["grid_final_objectives"][0.0] == pytest.approx(
        diagnostics["final_objective"]
    )


def test_admmq_beats_rtn_and_is_competitive_with_gptq_on_ill_conditioned_fixture():
    torch.manual_seed(0)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()
    hessian = _damped_hessian(x, damp=0.01)

    rtn_cfg = ADMMQConfig(bits=3, group_size=-1, sym=True, max_iter=1, pairswap_mode="off")
    quantized_rtn = _rtn_baseline(weight, rtn_cfg)

    gptq_layer = _make_layer(weight)
    # Compare the solvers on the same grid objective: ADMM-Q's search is unweighted.
    gptq_cfg = QuantizeConfig(
        bits=3, group_size=-1, sym=True, damp_percent=0.01,
        mse=MSEConfig(norm=2.0, input_weighted=False),
    )
    _, gptq_result = _run_solver(GPTQ, gptq_layer, gptq_cfg, x)

    admm_layer = _make_layer(weight)
    admm_cfg = ADMMQConfig(bits=3, group_size=-1, sym=True, max_iter=250, pairswap_mode="always")
    _, admm_result = _run_solver(ADMMQ, admm_layer, admm_cfg, x)

    rtn_error = _reconstruction_error(weight, quantized_rtn, hessian)
    gptq_error = _reconstruction_error(weight, gptq_result[0], hessian)
    admm_error = _reconstruction_error(weight, admm_result[0], hessian)

    assert admm_error < rtn_error, (admm_error, rtn_error)
    assert admm_error <= gptq_error * 1.10, (admm_error, gptq_error)


def test_admmq_reports_diagnostics_and_runs_pairswap_only_when_enabled():
    torch.manual_seed(3)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()

    off_solver, off_result = _run_solver(
        ADMMQ,
        _make_layer(weight),
        _small_config(pairswap_mode="off"),
        x,
    )
    assert off_solver.admmq_diagnostics["pairswap_ran"] is False
    assert off_solver.admmq_diagnostics["pairswap_flips"] == 0

    solver = ADMMQ(
        _make_layer(weight),
        qcfg=_small_config(
            pairswap_mode="always",
            max_iter=60,
            refresh_on_stagnation=True,
            stagnation_window=2,
            stagnation_tol=1.0,
        ),
    )
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    solver.quantize()
    diagnostics = solver.admmq_diagnostics

    assert 0 < diagnostics["iterations"] <= 60
    assert diagnostics["condition_number"] > 0.0
    assert diagnostics["refresh_attempts"] == 1
    assert isinstance(diagnostics["refresh_accepted"], bool)
    assert diagnostics["pairswap_ran"] is True
    assert diagnostics["pairswap_flips"] >= 0
    assert math.isfinite(diagnostics["final_objective"])
    assert diagnostics["final_objective"] <= diagnostics["initial_objective"] * 1.001
    assert diagnostics["fallback_reason"] is None
    assert off_result[0].shape == weight.shape


@pytest.mark.parametrize(("columns", "rounds"), [(IN_FEATURES, 0), (1, 1)])
def test_admmq_does_not_count_pairswap_when_no_round_can_run(columns, rounds):
    config = _small_config(group_size=-1, pairswap_mode="always", pairswap_rounds=rounds)
    weight = torch.randn(OUT_FEATURES, columns, generator=torch.Generator().manual_seed(4))
    solver, _ = _run_solver(ADMMQ, _make_layer(weight), config, _calibration()[:, :columns])

    diagnostics = solver.admmq_diagnostics
    assert diagnostics["iterations"] > 0
    assert diagnostics["pairswap_ran"] is False
    assert diagnostics["pairswap_flips"] == 0
    assert summarize_admmq_diagnostics({"proj": diagnostics})["pairswap_layers"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_admmq_eigh_failure_falls_back_to_rtn(monkeypatch, device):
    """A failed float64 eigendecomposition must not abort the model.

    The layer keeps the same per-group RTN projection the solver uses for its
    "did not improve" exit, so packing and replay see a normal grid.
    """

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(11)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration().to(device)
    config = _small_config()
    attempts = []

    def fail_eigh(operation, matrix):
        assert operation == "eigh"
        attempts.append(tuple(matrix.shape))
        raise torch._C._LinAlgError("injected eigendecomposition failure")

    monkeypatch.setattr("gptqmodel.quantization.admmq.linalg_dispatch", fail_eigh)
    solver, result = _run_solver(ADMMQ, _make_layer(weight).to(device), config, x)

    assert attempts, "the eigendecomposition was not attempted"
    diagnostics = solver.admmq_diagnostics
    assert diagnostics["fallback_to_rtn"] is True
    assert diagnostics["fallback_strategy"] == "rtn"
    assert diagnostics["fallback_reason"] == "eigh_failure"
    assert diagnostics["status"] == "solved"
    assert diagnostics["converged"] is False
    assert diagnostics["stop_reason"] == "fallback"
    assert diagnostics["iterations"] == 0
    assert diagnostics["max_iter"] == config.max_iter
    assert diagnostics["pairswap_ran"] is False

    quantized, scale, zero, g_idx, duration, avg_loss, damp, samples = result
    assert bool(torch.isfinite(quantized).all())
    assert samples == x.shape[0]
    assert damp == 0.0
    torch.testing.assert_close(
        quantized,
        _rtn_grid_projection(weight.to(device), config, solver.module),
        rtol=0,
        atol=0,
    )
    assert solver.H is None


@pytest.mark.parametrize(
    ("corruption", "reason", "iterations"),
    [
        ("eigenvalues", "non_finite_eigenvalues", 0),
        ("eigenvectors", "non_finite_iterate", 1),
    ],
)
def test_admmq_non_finite_factorization_falls_back_to_rtn(
    monkeypatch, corruption, reason, iterations
):
    """A solver that returns NaN instead of raising must also recover."""

    torch.manual_seed(12)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()
    config = _small_config()
    real_eigh = torch.linalg.eigh
    attempts = []

    def corrupt_eigh(matrix):
        values, vectors = real_eigh(matrix)
        attempts.append(1)
        values = values.clone()
        vectors = vectors.clone()
        if corruption == "eigenvalues":
            values[0] = float("nan")
        else:
            vectors[0, 0] = float("nan")
        return values, vectors

    monkeypatch.setattr(torch.linalg, "eigh", corrupt_eigh)
    solver, result = _run_solver(ADMMQ, _make_layer(weight), config, x)

    assert attempts
    diagnostics = solver.admmq_diagnostics
    assert diagnostics["fallback_to_rtn"] is True
    assert diagnostics["fallback_reason"] == reason
    assert diagnostics["iterations"] == iterations
    quantized = result[0]
    assert bool(torch.isfinite(quantized).all())
    torch.testing.assert_close(
        quantized,
        _rtn_grid_projection(weight, config, solver.module),
        rtol=0,
        atol=0,
    )
    assert solver.H is None


def test_admmq_iterate_failure_preserves_completed_refresh(monkeypatch):
    weight, x, config = _refresh_fixture()
    control, _ = _run_solver(ADMMQ, _make_layer(weight), replace(config, max_iter=2), x)
    assert control.admmq_diagnostics["refresh_accepted"]

    def fail_third_step(step, *args):
        return float("nan") if step == 2 else admm_rho_at(step, *args)

    monkeypatch.setattr("gptqmodel.quantization.admmq.admm_rho_at", fail_third_step)
    solver, result = _run_solver(ADMMQ, _make_layer(weight), config, x)
    record = solver.admmq_diagnostics
    assert record["iterations"] == 3
    assert record["fallback_reason"] == "non_finite_iterate"
    assert record["condition_number"] == control.admmq_diagnostics["condition_number"]
    assert record["refresh_improvement"] == control.admmq_diagnostics["refresh_improvement"]
    summary = summarize_admmq_diagnostics({"proj": record})
    assert summary["refresh_attempted"] == 1
    assert summary["refresh_accepted_layers"] == ["proj"]
    assert summary["rtn_fallback_layers"] == ["proj"]
    torch.testing.assert_close(result[0], _rtn_grid_projection(weight, config, solver.module), rtol=0, atol=0)


def test_admmq_non_finite_loss_falls_back_to_rtn():
    """A finite but extreme weight/Hessian scale can overflow the objective."""

    torch.manual_seed(13)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 1e19
    x = torch.randn(CALIBRATION_SAMPLES, IN_FEATURES) * 1e18
    config = _small_config(bits=4, group_size=8, sym=True, max_iter=4, switch_iter=2)
    solver, result = _run_solver(ADMMQ, _make_layer(weight), config, x)

    diagnostics = solver.admmq_diagnostics
    assert diagnostics["fallback_to_rtn"] is True
    assert diagnostics["fallback_reason"] == "non_finite_loss"
    quantized = result[0]
    assert bool(torch.isfinite(quantized).all())
    torch.testing.assert_close(
        quantized,
        _rtn_grid_projection(weight, config, solver.module),
        rtol=0,
        atol=0,
    )
    assert solver.H is None


def test_admmq_rtn_fallback_raises_when_it_is_also_non_finite():
    """A corrupt source weight must not be published as a finite checkpoint."""

    torch.manual_seed(14)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    weight[0, 0] = float("inf")
    x = _calibration()
    config = _small_config(bits=4, group_size=8, sym=True, max_iter=4, switch_iter=2)

    with pytest.raises(ValueError, match="RTN fallback also produced non-finite"):
        _run_solver(ADMMQ, _make_layer(weight), config, x)


def test_admmq_fallback_reports_retry_instead_of_discarded_attempt(monkeypatch):
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=torch.Generator().manual_seed(5))
    config = _small_config(max_iter=2, pairswap_mode="always")
    solver = ADMMQ(_make_layer(weight), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(_calibration(), None)
    objective = solver._objective
    original_eigh = torch.linalg.eigh
    first_attempt = None

    def fail_after_recording_diagnostics(weight, quantized, hessian):
        nonlocal first_attempt
        if first_attempt is None and solver.admmq_diagnostics is not None:
            first_attempt = dict(solver.admmq_diagnostics)
            raise torch.OutOfMemoryError("injected after recording diagnostics")
        return objective(weight, quantized, hessian)

    def fail_retry_eigh(hessian):
        if first_attempt is not None:
            raise torch._C._LinAlgError("injected during retry factorization")
        return original_eigh(hessian)

    def replay_on_host(compute, *, source_device, stage, prepare_cpu):
        # Exercise the real solve callback twice without an accelerator.
        with pytest.raises(torch.OutOfMemoryError, match="after recording diagnostics"):
            compute()
        prepare_cpu(source_device)
        return compute(), True

    monkeypatch.setattr(solver, "_objective", fail_after_recording_diagnostics)
    monkeypatch.setattr(torch.linalg, "eigh", fail_retry_eigh)
    monkeypatch.setattr(solver, "_run_with_accelerator_oom_cpu_fallback", replay_on_host)

    _, _, _, _, _, loss, _, _ = solver.quantize()
    assert first_attempt is not None
    assert first_attempt["iterations"] == 2
    assert first_attempt["pairswap_ran"] is True
    assert loss.startswith("fallback(rtn)")
    diagnostics = solver.admmq_diagnostics
    assert diagnostics["fallback_reason"] == "eigh_failure"
    assert diagnostics["iterations"] == 0
    assert diagnostics["condition_number"] is None
    assert diagnostics["pairswap_ran"] is False
    assert diagnostics["eigh_seconds"] > first_attempt["eigh_seconds"]


@pytest.mark.parametrize(
    ("max_iter", "switch_iter", "tol", "iterations", "stop_reason"),
    [
        pytest.param(3, 1, 0.0, 3, "max_iter", id="budget-exhausted"),
        pytest.param(3, 3, 1e9, 3, "max_iter", id="tolerance-met-at-cap"),
        pytest.param(10, 1, 1e9, 1, "early_stop", id="early-stop"),
    ],
)
def test_admmq_reports_convergence_and_stop_reason(max_iter, switch_iter, tol, iterations, stop_reason):
    torch.manual_seed(0)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    solver, _ = _run_solver(
        ADMMQ,
        _make_layer(weight),
        _small_config(max_iter=max_iter, switch_iter=switch_iter, early_stop_tol=tol),
        _calibration(),
    )
    diagnostics = solver.admmq_diagnostics
    assert diagnostics["status"] == "solved"
    assert diagnostics["iterations"] == iterations
    assert diagnostics["max_iter"] == max_iter
    assert diagnostics["stop_reason"] == stop_reason
    assert diagnostics["converged"] is (stop_reason == "early_stop")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_admmq_solver_reads_the_host_at_most_once_per_iteration():
    """Finiteness, stagnation and early-stop metrics share one host read."""

    torch.manual_seed(123)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()

    def solve(max_iter, profile):
        config = _small_config(
            max_iter=max_iter,
            update_iter=1,
            switch_iter=0,
            early_stop_tol=1e-30,
            refresh_on_stagnation=False,
        )
        solver = ADMMQ(_make_layer(weight).to("cuda"), qcfg=config)
        solver.quantizer.configure(perchannel=True)
        solver.add_batch(x.to("cuda"), None)
        if not profile:
            solver.quantize()
            return None, solver.admmq_diagnostics["iterations"]
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
        ) as trace:
            solver.quantize()
            torch.cuda.synchronize()
        # Scalar reads surface as ``_local_scalar_dense`` (``.item()``/bool)
        # and device-to-host transfers as ``_to_copy`` (``.tolist()``).
        reads = sum(
            1
            for event in trace.events()
            if event.key in ("aten::_local_scalar_dense", "aten::_to_copy")
        )
        return reads, solver.admmq_diagnostics["iterations"]

    solve(1, profile=False)
    short_reads, short_iterations = solve(6, profile=True)
    long_reads, long_iterations = solve(12, profile=True)

    assert short_reads > 0
    assert short_iterations == 6
    assert long_iterations == 12
    # Each additional iteration performs at most one batched device-to-host
    # read instead of one read per scalar metric.
    assert long_reads - short_reads <= long_iterations - short_iterations


@pytest.mark.parametrize(
    ("replacement", "reason"),
    [
        (lambda quantized: quantized + 1.0, "worse_than_rtn"),
        (lambda quantized: torch.full_like(quantized, float("nan")), "non_finite_objective"),
    ],
)
def test_admmq_records_rtn_fallback_reason(monkeypatch, replacement, reason):
    torch.manual_seed(0)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()
    solver = ADMMQ(
        _make_layer(weight),
        qcfg=_small_config(
            max_iter=2,
            switch_iter=1,
            early_stop_tol=0.0,
            pairswap_mode="always",
        ),
    )
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)

    def replace_pairswap(weight, quantized, hessian, grids):
        return replacement(quantized), 0

    monkeypatch.setattr(solver, "_pairswap", replace_pairswap)
    solver.quantize()
    diagnostics = solver.admmq_diagnostics
    assert diagnostics.get("fallback_to_rtn") is True
    assert diagnostics.get("fallback_strategy") == "rtn"
    assert diagnostics.get("fallback_reason") == reason
    assert diagnostics.get("stop_reason") == "max_iter"
    assert diagnostics.get("pairswap_ran") is True
    assert diagnostics.get("pairswap_flips") == 0


@pytest.mark.parametrize(("samples", "strategy"), [(0, "rtn"), (CALIBRATION_SAMPLES, "mean")])
def test_admmq_records_skipped_calibration_fallback(samples, strategy):
    torch.manual_seed(0)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    config = _small_config(fallback={"strategy": "mean", "threshold": CALIBRATION_SAMPLES + 1})
    solver = ADMMQ(_make_layer(weight), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    if samples:
        solver.add_batch(_calibration(), None)
    _, _, _, _, _, loss, _, observed_samples = solver.quantize()
    assert observed_samples == samples
    assert loss.startswith(f"fallback({strategy})")

    diagnostics = solver.admmq_diagnostics
    assert diagnostics["status"] == "skipped"
    assert diagnostics["reason"] == "insufficient_calibration"
    assert diagnostics["stop_reason"] == "skipped"
    assert diagnostics["iterations"] == 0
    assert diagnostics["fallback_to_rtn"] is (strategy == "rtn")
    assert diagnostics["fallback_strategy"] == strategy
    assert diagnostics["fallback_reason"] == "insufficient_calibration"


def test_admmq_embedding_diagnostics_are_skipped():
    embedding = nn.Embedding(8, 16, dtype=torch.float32).eval()
    solver = ADMMQ(embedding, qcfg=_small_config(group_size=4))
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(torch.randint(0, 8, (4, 5)), None)
    solver.quantize()

    diagnostics = getattr(solver, "admmq_diagnostics", None) or {}
    assert diagnostics.get("status") == "skipped"
    assert diagnostics.get("reason") == "embedding"
    assert diagnostics.get("stop_reason") == "skipped"
    assert diagnostics.get("fallback_to_rtn") is False
    assert diagnostics["fallback_strategy"] is None
    assert diagnostics.get("fallback_reason") is None


def test_admmq_diagnostics_summary_names_stop_reasons_and_distributions():
    layers = {
        "a": {
            "status": "solved",
            "converged": True,
            "stop_reason": "early_stop",
            "iterations": 5,
            "max_iter": 10,
            "condition_number": 10.0,
            "refresh_attempts": 1,
            "refresh_accepted": True,
            "pairswap_ran": True,
            "pairswap_flips": 3,
            "fallback_to_rtn": False,
            "fallback_reason": None,
            "grid_candidates": [0.0, 2.0],
            "grid_selected": 2.0,
            "grid_selection_gain": 0.1,
        },
        "b": {
            "status": "solved",
            "converged": False,
            "stop_reason": "max_iter",
            "iterations": 10,
            "max_iter": 10,
            "condition_number": float("inf"),
            "refresh_attempts": 0,
            "refresh_accepted": False,
            "pairswap_ran": False,
            "pairswap_flips": 0,
            "fallback_to_rtn": False,
            "fallback_reason": None,
        },
        "c": {
            "status": "solved",
            "converged": False,
            "stop_reason": "max_iter",
            "iterations": 10,
            "max_iter": 10,
            "condition_number": 30.0,
            "refresh_attempts": 0,
            "refresh_accepted": False,
            "pairswap_ran": False,
            "pairswap_flips": 0,
            "fallback_to_rtn": True,
            "fallback_reason": "worse_than_rtn",
        },
        "d": {
            "status": "skipped",
            "converged": False,
            "stop_reason": "skipped",
            "iterations": 0,
            "max_iter": 10,
            "condition_number": None,
            "refresh_attempts": 0,
            "refresh_accepted": False,
            "pairswap_ran": False,
            "pairswap_flips": 0,
            "fallback_to_rtn": True,
            "fallback_reason": "insufficient_calibration",
        },
    }

    summary = summarize_admmq_diagnostics(layers)
    assert summary["layers"] == 4
    assert summary["solved"] == 3
    assert summary["skipped"] == 1
    assert summary["early_stop_layers"] == ["a"]
    assert summary["max_iter_layers"] == ["b", "c"]
    assert summary["rtn_fallback_layers"] == ["c", "d"]
    assert summary["rtn_fallback_reasons"] == {
        "insufficient_calibration": 1,
        "worse_than_rtn": 1,
    }
    assert summary["refresh_attempted"] == 1
    assert summary["refresh_accepted"] == 1
    assert summary["refresh_accepted_layers"] == ["a"]
    assert summary["pairswap_layers"] == 1
    assert summary["pairswap_flips"] == 3
    assert summary["pairswap_layers_with_flips"] == ["a"]
    assert summary["condition_number"] == {"min": 10.0, "median": 20.0, "max": 30.0}
    assert summary["condition_number_nonfinite"] == 1
    assert summary["iterations"] == {"min": 5.0, "median": 10.0, "max": 10.0}
    assert summary["grid_selected_layers"] == ["a"]
    assert summary["grid_selection_gain"] == {"min": 0.1, "median": 0.1, "max": 0.1}

    alert = admmq_diagnostics_alert(summary)
    assert alert is not None
    assert "skipped=1" in alert
    assert "rtn_fallback=2" in alert
    assert "condition_number_nonfinite=1" in alert
    assert "insufficient_calibration:1" in alert
    assert "worse_than_rtn:1" in alert


def test_admmq_diagnostics_alert_is_silent_for_a_clean_run():
    summary = {
        "layers": 2,
        "solved": 2,
        "skipped": 0,
        "rtn_fallback": 0,
        "rtn_fallback_reasons": {},
        "condition_number_nonfinite": 0,
    }

    assert admmq_diagnostics_alert(summary) is None


def test_admmq_pairswap_auto_uses_the_condition_number_gate():
    layer = _make_layer(torch.zeros(OUT_FEATURES, IN_FEATURES))
    always = ADMMQ(layer, qcfg=ADMMQConfig(pairswap_mode="always"))
    off = ADMMQ(layer, qcfg=ADMMQConfig(pairswap_mode="off"))
    auto = ADMMQ(
        layer,
        qcfg=ADMMQConfig(pairswap_mode="auto", pairswap_condition_threshold=1e4),
    )

    assert always._should_pairswap(1.0) is True
    assert off._should_pairswap(1e9) is False
    assert auto._should_pairswap(1e3) is False
    assert auto._should_pairswap(1e5) is True
    assert auto._should_pairswap(float("inf")) is True
    assert auto._should_pairswap(float("nan")) is False


def test_admmq_desc_act_round_trips_to_natural_column_order():
    torch.manual_seed(5)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    x = _calibration()
    cfg = _small_config(desc_act=True)

    solver, result = _run_solver(ADMMQ, _make_layer(weight), cfg, x)
    quantized, scale, zero, g_idx, *_ = result

    assert quantized.shape == weight.shape
    assert g_idx.shape == (IN_FEATURES,)
    codes = torch.round(quantized / scale[:, g_idx]) + zero[:, g_idx]
    assert torch.allclose(quantized, scale[:, g_idx] * (codes - zero[:, g_idx]))
    assert solver.H is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("desc_act", [False, True])
@pytest.mark.parametrize("error_type", [torch.OutOfMemoryError, RuntimeError])
def test_admmq_retries_only_allocation_failures_from_pristine_state(monkeypatch, desc_act, error_type):
    cpu_weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=torch.Generator().manual_seed(37))
    x = _calibration().round()
    x[:, 7] = 0
    x[:, 2] += x[:, 1]
    assert (x[:, 2] @ x[:, 1]).abs() > 0
    config = _small_config(desc_act=desc_act, max_iter=8, refresh_on_stagnation=False)
    device = torch.device("cuda", torch.cuda.current_device())
    solver = ADMMQ(_make_layer(cpu_weight).to(device), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x.to(device), None)
    _, expected = _run_solver(ADMMQ, _make_layer(cpu_weight), config, x)

    project = solver._project
    attempts = []

    def project_with_failure(weight, grids, *args, **kwargs):
        attempts.append(weight.device.type)
        if attempts == ["cuda"] * 4:
            # RTN plus two completed ADMM iterations preceded the failure.
            raise error_type("injected out of memory" if error_type is torch.OutOfMemoryError else "injected solver error")
        return project(weight, grids, *args, **kwargs)

    monkeypatch.setattr(solver, "_project", project_with_failure)
    if error_type is RuntimeError:
        with pytest.raises(RuntimeError, match="injected solver error"):
            solver.quantize()
        assert attempts == ["cuda"] * 4
    else:
        actual = solver.quantize()
        assert attempts[:4] == ["cuda"] * 4
        assert set(attempts[4:]) == {"cpu"}
        assert actual[0].device == device
        for tensor, reference in zip(actual[:4], expected[:4]):
            torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
        assert actual[5] == pytest.approx(expected[5], rel=1e-6)
    assert solver.H is None
    torch.testing.assert_close(solver.module.weight.cpu(), cpu_weight, rtol=0, atol=0)


@pytest.mark.parametrize("device_type", ["mps", "xpu", "xla"])
def test_admmq_solve_device_keeps_qualified_families_and_hosts_the_rest(device_type):
    solver = ADMMQ(_make_layer(torch.ones(2, 4)), qcfg=_small_config())

    assert solver._solve_device(torch.device("cpu")) == torch.device("cpu")
    assert solver._solve_device(torch.device("cuda", 1)) == torch.device("cuda", 1)
    assert solver._solve_device(torch.device(device_type)) == torch.device("cpu")


def test_admmq_solve_device_hosts_npu():
    try:
        device = torch.device("npu")
    except (RuntimeError, ValueError):
        pytest.skip("this Torch build has no NPU device type")

    solver = ADMMQ(_make_layer(torch.ones(2, 4)), qcfg=_small_config())
    assert solver._solve_device(device) == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("desc_act", [False, True])
def test_admmq_unqualified_device_restarts_the_solve_on_the_host(monkeypatch, desc_act):
    cpu_weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=torch.Generator().manual_seed(41))
    x = _calibration().round()
    x[:, 7] = 0
    x[:, 2] += x[:, 1]
    config = _small_config(desc_act=desc_act, max_iter=8, refresh_on_stagnation=False)
    _, expected = _run_solver(ADMMQ, _make_layer(cpu_weight), config, x)

    class HostSolveADMMQ(ADMMQ):
        def _solve_device(self, source_device):
            # Stand in for a device family that cannot run the float64
            # factorization, without requiring that family in CI.
            return torch.device("cpu")

    device = torch.device("cuda", torch.cuda.current_device())
    solver = HostSolveADMMQ(_make_layer(cpu_weight).to(device), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x.to(device), None)

    solve = solver._admm_weight_solve
    seen = []

    def record_solve(weight, hessian, *, eigh_durations):
        seen.append((weight.device.type, hessian.device.type))
        return solve(weight, hessian, eigh_durations=eigh_durations)

    monkeypatch.setattr(solver, "_admm_weight_solve", record_solve)
    actual = solver.quantize()

    assert seen == [("cpu", "cpu")]
    assert actual[0].device == device
    for tensor, reference in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
    assert actual[5] == pytest.approx(expected[5], rel=1e-6)
    assert solver.H is None
    torch.testing.assert_close(solver.module.weight.cpu(), cpu_weight, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("spectrum", "expected"),
    [
        ([0.0, 0.0, 2.0, 2.0], math.inf),
        ([0.0, 0.0], math.inf),
        ([1e-20, 2.0], 2e20),
        ([0.5, 2.0], 4.0),
    ],
)
def test_admmq_condition_number_keeps_null_and_small_eigenvalues(spectrum, expected):
    solver = ADMMQ(_make_layer(torch.ones(2, 4)), qcfg=_small_config())
    actual = solver._condition_number(torch.tensor(spectrum, dtype=torch.float64))
    assert actual == pytest.approx(expected, rel=1e-12)


def _penalty_schedule_fixture(correlation: float, **overrides):
    hessian = torch.tensor(
        [[1.0, correlation], [correlation, 1.0]], dtype=torch.float64
    )
    weight = torch.tensor(
        [[0.7, -0.2], [0.1, 0.4], [-0.3, 0.8], [0.2, -0.6]], dtype=torch.float64
    )
    config = ADMMQConfig(
        bits=3,
        group_size=-1,
        sym=True,
        damp_percent=1e-12,
        max_iter=3,
        update_iter=1,
        switch_iter=2,
        pairswap_mode="off",
        # The penalty schedule is independent of the MSE search, so pin it off
        # instead of inheriting the bit-adaptive default at 3 bits.
        mse=0,
        rho=0.1,
        rho_update=1.1,
        **overrides,
    )
    solver = ADMMQ(_make_layer(weight), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver._admm_weight_solve(weight, hessian, eigh_durations=[])
    return solver.admmq_diagnostics


def test_admmq_ill_conditioned_layers_use_the_adaptive_penalty_schedule():
    healthy = _penalty_schedule_fixture(0.0)
    moderate = _penalty_schedule_fixture(0.999993)
    severe = _penalty_schedule_fixture(0.999999)

    assert healthy["condition_number"] == pytest.approx(1.0)
    assert 5e4 < moderate["condition_number"] <= 3e5
    assert severe["condition_number"] > 3e5

    # The configured 0.1 / 1.1 schedule must survive on a well-conditioned
    # layer. Ill-conditioned layers take the paper's 0.05 (or 0.01 above
    # 3e5) initial penalty with the slower 1.05 growth.
    assert healthy["ill_conditioned"] is False
    assert moderate["ill_conditioned"] is True
    assert severe["ill_conditioned"] is True
    assert healthy["rho_initial"] == pytest.approx(0.1)
    assert moderate["rho_initial"] == pytest.approx(0.05)
    assert severe["rho_initial"] == pytest.approx(0.01)
    assert moderate["rho_update"] == pytest.approx(1.05)
    assert severe["rho_update"] == pytest.approx(1.05)

    # The recorded final penalty must be the selected schedule evaluated at the
    # last iteration the solver actually ran. Deriving it keeps the assertion
    # valid when convergence, not the schedule, changes.
    for diagnostics, rho_initial, rho_update in (
        (healthy, 0.1, 1.1),
        (moderate, 0.05, 1.05),
        (severe, 0.01, 1.05),
    ):
        expected = admm_rho_at(diagnostics["iterations"] - 1, rho_initial, rho_update, 1)
        assert diagnostics["rho_final"] == pytest.approx(expected)
    # Growth must be exercised, not only the first-iteration penalty.
    assert healthy["iterations"] >= 2
    assert moderate["iterations"] >= 2
    assert severe["iterations"] >= 2


def test_admmq_adaptive_penalty_can_be_disabled_for_an_ablation():
    diagnostics = _penalty_schedule_fixture(0.999999, adaptive_penalty=False)
    assert diagnostics["ill_conditioned"] is True
    assert diagnostics["rho_initial"] == pytest.approx(0.1)
    assert diagnostics["rho_update"] == pytest.approx(1.1)
    expected = admm_rho_at(diagnostics["iterations"] - 1, 0.1, 1.1, 1)
    assert diagnostics["rho_final"] == pytest.approx(expected)


def _float32_threshold_fixture(correlation_a: float, correlation_b: float):
    """Run the solver on a float32 correlation matrix that straddles a gate."""

    hessian = torch.tensor(
        [
            [1.0, correlation_a, correlation_b],
            [correlation_a, 1.0, correlation_a],
            [correlation_b, correlation_a, 1.0],
        ],
        dtype=torch.float32,
    )
    weight = torch.tensor(
        [
            [0.7, -0.2, 0.4],
            [0.1, 0.4, -0.3],
            [-0.3, 0.8, 0.2],
            [0.2, -0.6, 0.5],
        ],
        dtype=torch.float32,
    )
    config = ADMMQConfig(
        bits=3,
        group_size=-1,
        sym=True,
        damp_percent=1e-12,
        max_iter=3,
        update_iter=1,
        switch_iter=2,
        pairswap_mode="auto",
        mse=0,
        rho=0.1,
        rho_update=1.1,
    )
    solver = ADMMQ(_make_layer(weight), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver._admm_weight_solve(weight, hessian, eigh_durations=[])
    return solver.admmq_diagnostics


@pytest.mark.parametrize(
    ("correlation_a", "correlation_b", "threshold", "expected_rho"),
    [
        # The float64 spectrum is 50000.0004 while the float32 cast is
        # 49999.9977, so the cast would keep the configured schedule.
        (0.89428591728210449, 0.59962975978851318, 5e4, 0.05),
        # The float64 spectrum is 300000.0035 while the float32 cast is
        # 299999.9797, so the cast would select the moderate 0.05 branch.
        (0.9192969799041748, 0.69023799896240234, 3e5, 0.01),
    ],
)
def test_admmq_condition_number_uses_the_float64_spectrum(
    correlation_a, correlation_b, threshold, expected_rho
):
    hessian = torch.tensor(
        [
            [1.0, correlation_a, correlation_b],
            [correlation_a, 1.0, correlation_a],
            [correlation_b, correlation_a, 1.0],
        ],
        dtype=torch.float32,
    )
    eigenvalues64 = torch.linalg.eigh(hessian.double()).eigenvalues.clamp_min(0)
    condition64 = float(eigenvalues64[-1].item()) / float(eigenvalues64[0].item())
    eigenvalues32 = eigenvalues64.to(torch.float32)
    condition32 = float(eigenvalues32[-1].item()) / float(eigenvalues32[0].item())
    # The fixture must cross the gate only after the float32 cast; otherwise
    # the regression would not distinguish the two implementations.
    assert condition64 > threshold
    assert condition32 <= threshold

    diagnostics = _float32_threshold_fixture(correlation_a, correlation_b)
    assert diagnostics["condition_number"] == pytest.approx(condition64, rel=1e-12)
    assert diagnostics["ill_conditioned"] is True
    assert diagnostics["rho_initial"] == pytest.approx(expected_rho)
    assert diagnostics["rho_update"] == pytest.approx(1.05)
    assert diagnostics["pairswap_ran"] is True
    assert diagnostics["fallback_to_rtn"] is False


@pytest.mark.parametrize(
    ("grid_search", "failed_starts", "durations"),
    [
        pytest.param("off", 0, [1.25], id="one-grid"),
        pytest.param("always", 0, [1.25], id="two-grids"),
        pytest.param("always", 1, [1.25, 2.5], id="failed-primary"),
        pytest.param("always", 2, [1.25, 2.5], id="all-failed"),
    ],
)
def test_admmq_diagnostics_report_the_float64_eigh_cost(
    monkeypatch, grid_search, failed_starts, durations
):
    elapsed = 0.0
    attempts = 0
    eigh = torch.linalg.eigh

    def timed_eigh(matrix):
        nonlocal elapsed, attempts
        elapsed += durations[min(attempts, len(durations) - 1)]
        attempts += 1
        if attempts <= failed_starts:
            raise torch._C._LinAlgError("injected factorization failure")
        return eigh(matrix)

    monkeypatch.setattr(
        "gptqmodel.quantization.admmq.time",
        SimpleNamespace(time=time, perf_counter=lambda: elapsed),
    )
    monkeypatch.setattr(torch.linalg, "eigh", timed_eigh)
    config = _small_config(max_iter=1, grid_search=grid_search)
    weight = torch.ones(OUT_FEATURES, IN_FEATURES)
    solver, result = _run_solver(ADMMQ, _make_layer(weight), config, _calibration())
    diagnostics = solver.admmq_diagnostics

    assert attempts == len(durations)
    assert len(diagnostics.get("grid_failed_starts", ())) == failed_starts
    torch.testing.assert_close(result[0], weight, rtol=0, atol=0)
    assert diagnostics["eigh_seconds"] == sum(durations)

    summary = summarize_admmq_diagnostics({
        "proj": diagnostics,
        "untimed": {"eigh_seconds": None},
        "nonfinite": {"eigh_seconds": float("nan")},
    })
    assert summary["eigh_seconds"] == dict.fromkeys(("min", "median", "max"), sum(durations))
    assert summary["eigh_seconds_total"] == sum(durations)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_admmq_eigh_timing_does_not_synchronize_the_stream(monkeypatch):
    """The eigh diagnostic must not block the host with stream synchronizations."""

    torch.manual_seed(123)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES) * 0.2
    config = _small_config(
        max_iter=1,
        update_iter=1,
        switch_iter=0,
        refresh_on_stagnation=False,
        pairswap_mode="off",
        grid_search="off",
    )
    solver = ADMMQ(_make_layer(weight).to("cuda"), qcfg=config)
    x = _calibration().to("cuda")
    hessian = x.t() @ x

    synchronizations = []
    real_stream_synchronize = torch.cuda.Stream.synchronize
    real_event_synchronize = torch.cuda.Event.synchronize
    real_synchronize = torch.cuda.synchronize

    def counting_stream_synchronize(stream):
        synchronizations.append("stream")
        return real_stream_synchronize(stream)

    def counting_event_synchronize(event):
        synchronizations.append("event")
        return real_event_synchronize(event)

    def counting_synchronize(device=None):
        synchronizations.append("device")
        return real_synchronize(device)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", counting_stream_synchronize)
    monkeypatch.setattr(torch.cuda.Event, "synchronize", counting_event_synchronize)
    monkeypatch.setattr(torch.cuda, "synchronize", counting_synchronize)

    durations = []
    solver._prepare_admm_system(weight.to("cuda"), hessian, eigh_durations=durations)

    assert synchronizations == []
    assert len(durations) == 1
    assert durations[0].seconds() > 0.0


def test_admmq_auto_pairswap_refines_rank_deficient_calibration():
    # Both column pairs are correlated, with no dead input columns. The
    # positive damping is below FP32 resolution, leaving two null directions.
    generator = torch.Generator().manual_seed(2)
    weight = torch.rand(4, 4, generator=generator) - 0.5
    x = torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 1.]]).repeat(16, 1)
    hessian = 2.0 * x.double().t() @ x.double() / x.shape[0]
    assert torch.linalg.matrix_rank(hessian) == 2
    assert (hessian.diagonal() > 0).all()
    results = {}
    for mode in ("off", "auto", "always"):
        config = _small_config(
            bits=3, group_size=2, sym=True, damp_percent=1e-10,
            max_iter=1, pairswap_mode=mode, pairswap_rounds=2, pairswap_batch=8,
        )
        solver, result = _run_solver(ADMMQ, _make_layer(weight), config, x)
        results[mode] = result
        if mode != "off":
            assert solver.admmq_diagnostics["pairswap_flips"] > 0
            assert math.isinf(solver.admmq_diagnostics["condition_number"])
        assert solver.H is None

    # Compare actual returned weights against an independent FP64 objective,
    # not the solver's recorded error. AUTO must take the same refinement as
    # the explicit policy and retain its quantized weights and group metadata.
    before = _reconstruction_error(weight.double(), results["off"][0].double(), hessian)
    after = _reconstruction_error(weight.double(), results["auto"][0].double(), hessian)
    # PairSwap's gain is bit-width dependent; at 3 bits the measured
    # reconstruction error drops by about 20%, so require a clear improvement
    # rather than the 2-bit-specific 50% threshold.
    assert after < before * 0.9
    for actual, expected in zip(results["auto"][:4], results["always"][:4]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_admmq_solve_preserves_codes_under_bf16_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA with BF16 support")
    generator = torch.Generator().manual_seed(123)
    source = torch.empty(32, 128).uniform_(-0.088, 0.088, generator=generator)
    inputs = torch.randn(256, 128, generator=generator)
    inputs[:, :10] += inputs[:, 10:20]
    layer = _make_layer(source).to(device)
    inputs = inputs.to(device)
    config = ADMMQConfig(bits=4, group_size=128, max_iter=16)

    def run(autocast):
        solver = ADMMQ(layer, qcfg=config)
        solver.quantizer.configure(perchannel=True)
        solver.add_batch(inputs, None)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
            assert torch.is_autocast_enabled(device) == autocast
            weight, scale, zero, groups, *_ = solver.quantize()
        codes = ((weight / scale[:, groups]).round() + zero[:, groups]).to(torch.int32)
        assert torch.isfinite(weight).all()
        assert layer.weight.dtype == torch.float32
        return codes, weight, scale, zero, groups

    expected = run(False)
    actual = run(True)
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_admm_damping_keeps_high_finite_curvature_in_range(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    torch.manual_seed(1211)
    weight = torch.randn(8, 32, device=device) * 0.15
    config = _small_config(
        bits=4, group_size=8, damp_percent=0.05, max_iter=12, switch_iter=4,
        pairswap_mode="off", grid_search="off", refresh_on_stagnation=False,
    )
    matrix = torch.eye(32, device=device)
    matrix[:8, 8:16] = 0.0625
    matrix[8:16, :8] = 0.0625

    def run(power):
        task = ADMMQ(_make_layer(weight.cpu()).to(device), qcfg=config)
        task.quantizer.configure(perchannel=True)
        hessian = matrix * 2.0**power
        diagonal = hessian.diagonal().double()
        expected = diagonal + diagonal.mean() * config.damp_percent
        quantized, grids = task._admm_weight_solve(weight, hessian, eigh_durations=[])
        torch.testing.assert_close(hessian.diagonal(), expected.float(), rtol=1e-7, atol=0)
        assert task.admmq_diagnostics["status"] == "solved"
        return quantized, grids

    reference, reference_grids = run(120)
    actual, grids = run(124)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for grid, expected_grid in zip(grids, reference_grids):
        torch.testing.assert_close(grid.scale, expected_grid.scale, rtol=0, atol=0)
        torch.testing.assert_close(grid.zero, expected_grid.zero, rtol=0, atol=0)
