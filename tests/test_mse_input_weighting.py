# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The GPTQ scale search weighted by calibration input energy, and its default."""

import json

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization import FOEM, GPTAQ, GPTQ
from gptqmodel.quantization.config import (
    _AUTO_MSE_MAX_BITS,
    ADMMQConfig,
    AWQConfig,
    FOEMConfig,
    GPTAQConfig,
    GPTQConfig,
    MSEConfig,
    QQQConfig,
    QuantizeConfig,
    RTNConfig,
    mse_search_exponent,
)
from gptqmodel.quantization.quantizer import (
    MSE_SHRINK_GRID,
    MSE_SHRINK_MAXSHRINK,
    FitLimits,
    Quantizer,
)
from gptqmodel.quantization.rtn import RTN


COLUMNS = 32
SOLVERS = {"gptq": GPTQ, "gptaq": GPTAQ, "foem": FOEM}


def _config(kind="gptq", **overrides):
    variant = {
        "gptaq": {"gptaq": GPTAQConfig()},
        "foem": {"foem": FOEMConfig(alpha=0.25, beta=0.25)},
    }.get(kind, {})
    values = {
        "bits": 4, "group_size": 8, "act_group_aware": False, "offload": OffloadConfig(enabled=False),
        **variant, **overrides,
    }
    return QuantizeConfig(**values)


def _quantizer(config):
    quantizer = Quantizer(config)
    quantizer.configure(perchannel=True)
    return quantizer


def _solve(config, weight, inputs, kind="gptq"):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    named = NamedModule(layer, name="layer", full_name="layer", layer_index=0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [inputs]
    task = SOLVERS[kind](named, config)
    task.quantizer.configure(perchannel=True)
    task.add_batch(inputs, layer(inputs))
    return task.quantize()[0]


def _oracle_scale(row, energy, *, bits, p):
    """Try every candidate for one symmetric row in FP64, one at a time."""

    row, energy = row.double(), energy.double()
    half, top = 2 ** (bits - 1), 2**bits - 1
    best_error, best_scale = float("inf"), None
    for step in range(int(MSE_SHRINK_GRID * MSE_SHRINK_MAXSHRINK)):
        scale = 2 * row.abs().max() * (1 - step / MSE_SHRINK_GRID) / top
        decoded = ((row / scale).round() + half).clamp(0, top).sub(half) * scale
        error = float((energy * (decoded - row).abs() ** p).sum())
        if error < best_error:
            best_error, best_scale = error, float(scale)
    return best_scale


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("p", [2.0, 2.8])
def test_weighted_search_matches_a_sequential_oracle(bits, p):
    torch.manual_seed(bits)
    weight = torch.randn(6, COLUMNS)
    energy = torch.rand(COLUMNS) ** 4 * 1e3
    quantizer = _quantizer(_config(bits=bits, mse=p))

    grid = quantizer.fit_weight(weight, FitLimits.for_dtype(torch.float32), energy)

    expected = [_oracle_scale(row, energy, bits=bits, p=p) for row in weight]
    torch.testing.assert_close(grid.scale.flatten(), torch.tensor(expected), rtol=1e-6, atol=0)
    plain = _quantizer(_config(bits=bits, mse=p)).fit_weight(weight, FitLimits.for_dtype(torch.float32))
    if bits <= 4:
        assert not torch.equal(grid.scale, plain.scale), "the weights never changed a choice"


@pytest.mark.parametrize("factor", [1.0, 2.0**40, 2.0**-40])
def test_constant_energy_selects_the_unweighted_grid(factor):
    torch.manual_seed(0)
    weight = torch.randn(16, COLUMNS)
    limits = FitLimits.for_dtype(torch.float16)
    plain = _quantizer(_config(mse=2.0)).fit_weight(weight, limits)
    same = _quantizer(_config(mse=2.0)).fit_weight(weight, limits, torch.full((COLUMNS,), factor))
    assert torch.equal(plain.scale, same.scale)
    assert torch.equal(plain.zero, same.zero)


def test_columns_without_input_do_not_shape_the_grid():
    weight = torch.tensor([[1.0, 0.31, -0.52, 3.0]])
    limits = FitLimits.for_dtype(torch.float32)
    live = _quantizer(_config(group_size=4)).fit_weight(weight, limits, torch.tensor([1.0, 1.0, 1.0, 0.0]))
    full = _quantizer(_config(group_size=4, mse=0)).fit_weight(weight, limits)
    assert live.scale.item() < full.scale.item()
    none = _quantizer(_config(group_size=4)).fit_weight(weight, limits, torch.zeros(4))
    assert torch.equal(none.scale, full.scale)


def test_energy_must_name_each_fitted_column():
    quantizer = _quantizer(_config())
    with pytest.raises(ValueError, match="one value per fitted column"):
        quantizer.fit_weight(torch.randn(2, 8), FitLimits.for_dtype(torch.float32), torch.ones(4))
    with pytest.raises(ValueError, match="per-channel weight fit"):
        quantizer.find_params(torch.randn(2, 8), weight=False, energy=torch.ones(8))


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem"])
@pytest.mark.parametrize(
    "layout",
    [
        {"group_size": -1},
        {"group_size": -1, "desc_act": True},
        {"group_size": 8},
        {"group_size": 8, "desc_act": True},
        {"group_size": 8, "act_group_aware": True},
        {"group_size": 8, "desc_act": True, "static_groups": True},
        {"group_size": 12, "desc_act": True},
    ],
    ids=lambda value: "-".join(f"{key}={item}" for key, item in value.items()),
)
def test_every_fit_receives_the_energy_of_its_own_columns(monkeypatch, kind, layout):
    """Identify each fitted column by its weight and check it kept its own energy."""

    # One-hot inputs give a diagonal Hessian, so no error propagates and every
    # column keeps the unique weight that identifies it.
    amplitude = 1.0 + torch.randperm(COLUMNS, generator=torch.Generator().manual_seed(3)).float()
    dead = 5
    amplitude[dead] = 0.0
    inputs = torch.diag(amplitude)
    weight = torch.stack([torch.arange(1.0, COLUMNS + 1), -torch.arange(1.0, COLUMNS + 1)])
    energy_of = {float(column + 1): float(amplitude[column] ** 2) for column in range(COLUMNS)}
    energy_of[0.0] = 0.0  # a dead column's weight is zeroed before the fit

    seen = []
    original = Quantizer.fit_weight

    def checked(self, x, limits, energy=None):
        assert energy is not None
        expected = torch.tensor([energy_of[round(float(value), 4)] for value in x[0]])
        ratio = energy / expected
        live = expected > 0
        assert torch.equal(energy[~live], expected[~live]), "a dead column carried a placeholder"
        torch.testing.assert_close(ratio[live], ratio[live][:1].expand_as(ratio[live]))
        seen.append(x.shape[1])
        return original(self, x, limits, energy)

    monkeypatch.setattr(Quantizer, "fit_weight", checked)
    config = _config(kind, damp_percent=0.01, **layout)
    if kind == "foem":
        config.foem = FOEMConfig(alpha=0.0, beta=0.0)
    if kind == "gptaq":
        config.gptaq = GPTAQConfig(alpha=0.0)
    _solve(config, weight, inputs, kind)
    assert sum(seen) >= COLUMNS


@pytest.mark.parametrize("bits", [3, 4])
def test_default_lowers_held_out_output_error(bits):
    torch.manual_seed(1)
    mix = torch.randn(COLUMNS, COLUMNS) * torch.logspace(0, -2, COLUMNS)
    fitted, held_out = torch.randn(1024, COLUMNS) @ mix.T, torch.randn(1024, COLUMNS) @ mix.T
    weight = torch.randn(64, COLUMNS)

    def error(**overrides):
        quantized = _solve(_config(bits=bits, **overrides), weight, fitted)
        return float(((weight - quantized) @ held_out.T).square().sum())

    assert error() < error(mse=0)


def test_automatic_search_needs_calibration_statistics():
    torch.manual_seed(2)
    weight = torch.randn(4, COLUMNS)
    limits = FitLimits.for_dtype(torch.float32)
    off = _quantizer(_config(mse=0)).fit_weight(weight, limits)
    assert torch.equal(_quantizer(_config()).fit_weight(weight, limits).scale, off.scale)

    layer = nn.Linear(COLUMNS, 4, bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    rtn = [
        RTN(module=layer, qcfg=RTNConfig(bits=4, group_size=8, offload=OffloadConfig(enabled=False), **mse)).quantize()[0]
        for mse in ({}, {"mse": 0})
    ]
    assert torch.equal(*rtn)


@pytest.mark.parametrize("kind", sorted(SOLVERS))
def test_automatic_search_stops_above_its_bit_limit(kind):
    torch.manual_seed(5)
    weight, inputs = torch.randn(8, COLUMNS), torch.randn(256, COLUMNS) * torch.logspace(0, -2, COLUMNS)

    def searches(bits, mse=None):
        overrides = {} if mse is None else {"mse": mse}
        found = _solve(_config(kind, bits=bits, **overrides), weight, inputs, kind)
        return not torch.equal(found, _solve(_config(kind, bits=bits, mse=0), weight, inputs, kind))

    assert searches(_AUTO_MSE_MAX_BITS)
    assert not searches(_AUTO_MSE_MAX_BITS + 1)
    # An explicit exponent is a request, whatever the width.
    assert searches(_AUTO_MSE_MAX_BITS + 1, mse=2.0)


def test_bit_limit_follows_the_module_not_the_run():
    config = _config(bits=4)
    assert mse_search_exponent(config, True) == 2.0
    config.bits = 8
    assert mse_search_exponent(config, True) == 0.0


def test_opting_out_of_the_weighting():
    torch.manual_seed(4)
    weight, energy = torch.randn(16, COLUMNS), torch.rand(COLUMNS) ** 4
    limits = FitLimits.for_dtype(torch.float32)

    def scale(mse, *args):
        return _quantizer(_config(mse=mse)).fit_weight(weight, limits, *args).scale

    unweighted = MSEConfig(norm=2.0, input_weighted=False)
    assert torch.equal(scale(unweighted, energy), scale(2.0))
    assert not torch.equal(scale(2.0, energy), scale(2.0))
    assert torch.equal(scale(MSEConfig(input_weighted=False), energy), scale(0))


@pytest.mark.parametrize("config_type", [ADMMQConfig, AWQConfig, QQQConfig, RTNConfig])
def test_methods_that_cannot_weight_the_search_keep_it_off(config_type):
    assert config_type(bits=4).mse.norm == 0.0


@pytest.mark.parametrize(
    "mse, saved",
    [
        (MSEConfig(), None),
        (0, 0.0),
        (2.4, 2.4),
        (MSEConfig(norm=2.0, input_weighted=False), {"norm": 2.0, "input_weighted": False}),
    ],
    ids=["automatic", "off", "exponent", "unweighted"],
)
def test_setting_survives_a_save(mse, saved):
    config = GPTQConfig(bits=4, group_size=128, mse=mse)
    payload = json.loads(json.dumps(config.to_dict(), default=str))
    assert payload["meta"]["mse"] == saved
    assert QuantizeConfig.from_quant_config(payload).mse == config.mse


def test_per_module_rule_can_turn_the_search_off():
    config = GPTQConfig(bits=4, group_size=128, dynamic={"+:.*q_proj": {"mse": 0}})
    assert config.mse.norm is None
    assert config.resolve_module_config("model.layers.0.self_attn.q_proj").get("mse") == 0


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_input_weighted_must_be_a_bool(value):
    with pytest.raises(ValueError, match="input_weighted"):
        MSEConfig(input_weighted=value)
