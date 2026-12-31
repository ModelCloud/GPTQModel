# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ResComp / compensation-aware-error calibration math and configuration tests.

The reference equations are Algorithm 1 and Eq. (18)-(21) of the ResComp
paper.  Expected quantized weights are produced by an independent FP64
augmented least-squares oracle that never builds the paper's ``U``/``P``
factorization.
"""

import math

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization.config import (
    ADMMQConfig,
    AWQConfig,
    EXL3Config,
    FOEMConfig,
    G2PTQConfig,
    GPTAQConfig,
    GPTQConfig,
    JointQConfig,
    LPCDConfig,
    MagRConfig,
    QEPConfig,
    QQQConfig,
    QuantizeConfig,
    ResCompConfig,
    RTNConfig,
    TWLAConfig,
    native_correction_config_for_module,
    native_correction_requested,
)
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.rescomp import ResComp


def _named_layer(weight, *, device="cpu", routed=False):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.float32, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight.to(device=device, dtype=torch.float32))
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    if routed:
        named.state["is_routed_expert"] = True
    return named


def _fixed_quantizer(scale, zero_point, lo, hi):
    def quant(x):
        code = (torch.round(x / scale) + zero_point).clamp(lo, hi)
        return (code - zero_point) * scale

    return quant


def _run_fixed_grid(
    weight,
    calibration,
    native,
    *,
    alpha,
    beta,
    quant,
    blocksize=1,
    damp_percent=0.01,
    desc_act=False,
    static_groups=False,
    device="cpu",
    routed=False,
):
    named = _named_layer(weight, device=device, routed=routed)
    if native is not None:
        named.state[NATIVE_INPUTS_STATE_KEY] = [
            (0, native.T.contiguous().to(device=device))
        ]
    qcfg = QuantizeConfig(
        bits=3,
        group_size=-1,
        sym=True,
        desc_act=desc_act,
        act_group_aware=False,
        static_groups=static_groups,
        damp_percent=damp_percent,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=alpha, beta=beta, device="cpu"),
    )
    task = ResComp(named, qcfg)
    task.quantizer.configure(perchannel=True)
    task.quantizer.quantize = quant
    task.quantizer.scale = torch.tensor([[1.0]], device=device)
    task.quantizer.zero = torch.tensor([[0.0]], device=device)
    task._fit_weight_params = lambda *args, **kwargs: None
    task.add_batch(calibration.T.contiguous().to(device=device), None, batch_index=0)
    result = task.quantize(blocksize=blocksize)
    task.free()
    return result[0]


def _oracle_quantize(weight, calibration, native, *, alpha, beta, quant, damp_percent):
    """Independent FP64 per-column solve using augmented least squares."""

    w0 = weight.to(torch.float64).clone()
    x = calibration.to(torch.float64)
    f = native.to(torch.float64)
    n = x.shape[0]
    h = x @ x.T
    lam = damp_percent * torch.diagonal(h).mean()
    w = w0.clone()
    q_out = torch.zeros_like(w)
    for j in range(n):
        wj = w[:, j].clone()
        qj = quant(wj.reshape(-1, 1)).reshape(-1).to(torch.float64)
        q_out[:, j] = qj
        if j + 1 < n:
            rest = torch.arange(j + 1, n)
            residual = (
                alpha * torch.outer(wj, f[j] - x[j])
                + beta * torch.outer(w0[:, j] - wj, f[j])
            )
            rhs = residual - torch.outer(qj - wj, x[j])
            xj = x[rest]
            # Solve min || Z X_J - rhs ||^2 + lam || Z ||^2 independently.
            design = torch.cat(
                (xj.T, math.sqrt(lam) * torch.eye(rest.numel(), dtype=torch.float64)),
                dim=0,
            )
            target = torch.cat(
                (rhs.T, torch.zeros(rest.numel(), w.shape[0], dtype=torch.float64)),
                dim=0,
            )
            z = torch.linalg.lstsq(design, target).solution.T
            w[:, rest] = w[:, rest] + z
        w[:, j] = qj
    return q_out


_SPEC_W0 = torch.tensor(
    [[(5 * i + j - 4.3) / 3.0 for j in range(5)] for i in range(2)],
    dtype=torch.float32,
)
_SPEC_I = torch.eye(5)
_SPEC_X = torch.cat([_SPEC_I, _SPEC_I + torch.ones(5, 1) @ torch.ones(1, 5) / 5], dim=1)
_SPEC_F = _SPEC_X + 0.2 * torch.roll(_SPEC_X, 1, dims=0)


def test_rescomp_config_validation():
    config = ResCompConfig()
    assert config.alpha == pytest.approx(1.0)
    assert config.beta == pytest.approx(1.0)
    assert config.device == "auto"

    zero = ResCompConfig(alpha=0.0, beta=0.0, device=torch.device("cpu"))
    assert zero.alpha == 0.0 and zero.beta == 0.0

    for kwargs, field in (
        ({"alpha": -0.1}, "alpha"),
        ({"beta": -0.1}, "beta"),
        ({"alpha": float("nan")}, "alpha"),
        ({"beta": float("inf")}, "beta"),
    ):
        with pytest.raises(ValueError, match=f"ResCompConfig: `{field}`"):
            ResCompConfig(**kwargs)


def test_rescomp_config_serialization_roundtrip():
    config = GPTQConfig(
        bits=4,
        group_size=32,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=0.25, beta=0.5, device="cpu"),
    )
    payload = config.to_dict()
    assert payload["meta"]["rescomp"] == {"alpha": 0.25, "beta": 0.5, "device": "cpu"}

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored.rescomp, ResCompConfig)
    assert restored.rescomp.alpha == pytest.approx(0.25)
    assert restored.rescomp.beta == pytest.approx(0.5)
    assert restored.rescomp.device == "cpu"


def test_rescomp_config_dynamic_override_roundtrip():
    config = GPTQConfig(
        bits=4,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=0.25, beta=0.5, device="cpu"),
        dynamic={r".*\.q_proj$": {"rescomp": {"alpha": 1.0, "beta": 0.0, "device": "cpu"}}},
    )
    payload = config.to_dict()
    restored = QuantizeConfig.from_quant_config(payload)
    assert restored.dynamic[r".*\.q_proj$"]["rescomp"] == {
        "alpha": 1.0,
        "beta": 0.0,
        "device": "cpu",
    }


def test_rescomp_accepts_boolean_and_dict_forms():
    enabled = GPTQConfig(bits=4, offload=OffloadConfig(enabled=False), rescomp=True)
    assert isinstance(enabled.rescomp, ResCompConfig)
    assert enabled.rescomp.alpha == 1.0
    assert enabled.rescomp.beta == 1.0

    disabled = GPTQConfig(bits=4, offload=OffloadConfig(enabled=False), rescomp=False)
    assert disabled.rescomp is None

    parsed = GPTQConfig(
        bits=4,
        offload=OffloadConfig(enabled=False),
        rescomp={"alpha": 0.25, "beta": 0.5, "device": "cpu"},
    )
    assert parsed.rescomp.alpha == pytest.approx(0.25)
    assert parsed.rescomp.beta == pytest.approx(0.5)
    assert parsed.rescomp.device == "cpu"


def test_rescomp_checkpoint_factory_restores_solver():
    payload = GPTQConfig(
        bits=4,
        group_size=32,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=0.5, beta=0.75, device="cpu"),
    ).to_dict()
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored.rescomp, ResCompConfig)
    assert restored.rescomp.alpha == pytest.approx(0.5)
    assert restored.rescomp.beta == pytest.approx(0.75)
    assert restored.rescomp.device == "cpu"


def test_rescomp_dynamic_override_validates_numeric_fields():
    with pytest.raises(ValueError, match="rescomp"):
        GPTQConfig(
            bits=4,
            offload=OffloadConfig(enabled=False),
            dynamic={r".*\.q$": {"rescomp": {"alpha": float("nan")}}},
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"gptaq": GPTAQConfig()},
        {"foem": FOEMConfig()},
        {"g2ptq": G2PTQConfig()},
        {"jointq": JointQConfig()},
        {"magr": MagRConfig()},
        {"qep": QEPConfig()},
        {"lpcd": LPCDConfig()},
    ],
)
def test_rescomp_rejects_competing_solvers(extra):
    with pytest.raises(ValueError, match="rescomp"):
        GPTQConfig(bits=4, offload=OffloadConfig(enabled=False), rescomp=ResCompConfig(), **extra)


@pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (0.0, 1.0)])
def test_active_rescomp_rejects_mock_quantization(alpha, beta):
    with pytest.raises(ValueError, match="mock"):
        GPTQConfig(
            bits=4,
            offload=OffloadConfig(enabled=False),
            mock_quantization=True,
            rescomp=ResCompConfig(alpha=alpha, beta=beta),
        )


def test_direct_rescomp_task_rejects_mock_quantization_with_zero_coefficients():
    config = GPTQConfig(
        bits=4,
        offload=OffloadConfig(enabled=False),
        mock_quantization=True,
        rescomp=ResCompConfig(alpha=0.0, beta=0.0),
    )
    with pytest.raises(ValueError, match="mock"):
        ResComp(_named_layer(_SPEC_W0), config)


def test_rescomp_rejected_by_other_method_configs():
    with pytest.raises(ValueError, match="rescomp"):
        ADMMQConfig(bits=4, rescomp=ResCompConfig())


@pytest.mark.parametrize(
    "config_type", [AWQConfig, EXL3Config, RTNConfig, TWLAConfig, ADMMQConfig, QQQConfig]
)
def test_rescomp_dynamic_rule_requires_calibrated_gptq(config_type):
    rule = r".*\.q$"
    with pytest.raises(ValueError, match="rescomp"):
        config_type(offload=OffloadConfig(enabled=False), dynamic={rule: {"rescomp": True}})
    config_type(offload=OffloadConfig(enabled=False), dynamic={rule: {"rescomp": False}})


def test_gptaq_defaults_to_native_capture_without_explicit_config():
    named = _named_layer(_SPEC_W0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, _SPEC_F.T.contiguous())]
    task = GPTAQ(named)
    task.add_batch(_SPEC_X.T.contiguous(), None, batch_index=0)
    assert task._use_native_delta and task.nsamples == _SPEC_X.shape[1]
    assert torch.count_nonzero(task.dXXT)
    task.free()


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"rescomp": ResCompConfig(alpha=0.0, beta=0.0)}, False),
        ({"rescomp": ResCompConfig(alpha=1.0, beta=0.0)}, True),
        ({"rescomp": ResCompConfig(alpha=0.0, beta=1.0)}, True),
        ({"rescomp": ResCompConfig(alpha=1.0, beta=1.0)}, True),
        ({"dynamic": {r".*\.q$": {"rescomp": {"alpha": 0.0, "beta": 0.0}}}}, False),
        ({"dynamic": {r".*\.q$": {"rescomp": {"alpha": 0.0, "beta": 0.25}}}}, True),
    ],
)
def test_native_correction_requested_for_rescomp(settings, expected):
    assert native_correction_requested(GPTQConfig(bits=4, offload=OffloadConfig(enabled=False), **settings)) is expected


def test_native_correction_config_for_module_rescomp():
    config = GPTQConfig(
        bits=4,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=0.0, beta=0.5, device="meta"),
        dynamic={r".*\.q$": {"rescomp": {"alpha": 0.25, "beta": 0.25, "device": "cpu"}}},
    )
    consumer, device = native_correction_config_for_module(config, "model.layers.0.self_attn.q")
    assert isinstance(consumer, ResCompConfig)
    assert consumer.alpha == pytest.approx(0.25)
    assert consumer.beta == pytest.approx(0.25)
    assert device == "cpu"

    consumer, device = native_correction_config_for_module(config, "model.layers.0.self_attn.k")
    assert isinstance(consumer, ResCompConfig)
    assert consumer.alpha == 0.0 and consumer.beta == pytest.approx(0.5)
    assert device == "meta"


@pytest.mark.parametrize("blocksize", [1, 2, 5])
@pytest.mark.parametrize("alpha,beta", [(1.0, 1.0), (0.25, 0.25), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)])
def test_rescomp_fixed_grid_matches_fp64_oracle(alpha, beta, blocksize):
    quant = _fixed_quantizer(scale=0.5, zero_point=4, lo=0, hi=7)
    got = _run_fixed_grid(
        _SPEC_W0,
        _SPEC_X,
        _SPEC_F,
        alpha=alpha,
        beta=beta,
        quant=quant,
        blocksize=blocksize,
    )
    expected = _oracle_quantize(
        _SPEC_W0,
        _SPEC_X,
        _SPEC_F,
        alpha=alpha,
        beta=beta,
        quant=quant,
        damp_percent=0.01,
    ).to(torch.float32)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_rescomp_transpose_counterexample():
    """Using X F^T instead of F X^T changes the third-column code."""

    quant = _fixed_quantizer(scale=0.5, zero_point=4, lo=0, hi=7)
    got = _run_fixed_grid(
        _SPEC_W0, _SPEC_X, _SPEC_F, alpha=0.0, beta=1.0, quant=quant, blocksize=1
    )
    expected = _oracle_quantize(
        _SPEC_W0, _SPEC_X, _SPEC_F, alpha=0.0, beta=1.0, quant=quant, damp_percent=0.01
    ).to(torch.float32)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    # The F X^T form gives 1.5 at row 1, column 3; X F^T gives 1.0.
    assert got[1, 3].item() == pytest.approx(1.5)


_SNAP_W0 = torch.tensor([[2.0, 2.0, 1.0]])
_SNAP_X = torch.tensor([[-2.0, 1.0, 2.0], [0.0, 1.0, 0.0], [1.0, -1.0, -1.0]])
_SNAP_F = torch.tensor([[-2.5, 2.0, 2.5], [-0.5, 0.5, 0.5], [2.0, -0.5, -1.5]])


@pytest.mark.parametrize("blocksize", [1, 2, 3])
def test_rescomp_uses_pre_update_snapshot_across_blocks(blocksize):
    quant = _fixed_quantizer(scale=1.0, zero_point=2, lo=0, hi=4)
    got = _run_fixed_grid(
        _SNAP_W0,
        _SNAP_X,
        _SNAP_F,
        alpha=1.0,
        beta=1.0,
        quant=quant,
        blocksize=blocksize,
    )
    expected = _oracle_quantize(
        _SNAP_W0, _SNAP_X, _SNAP_F, alpha=1.0, beta=1.0, quant=quant, damp_percent=0.01
    ).to(torch.float32)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    assert got[0].tolist() == pytest.approx([2.0, 2.0, 0.0], abs=1e-5)


def test_rescomp_p2_applies_when_native_equals_calibration():
    """With F == X the P1 term vanishes but P2 is still non-zero."""

    x = torch.tensor(
        [
            [-2.0, -2.0, -2.0, -2.0],
            [-2.0, -2.0, -2.0, -1.0],
            [-2.0, -1.0, -1.0, 0.0],
        ]
    )
    w0 = torch.tensor([[1.4, 1.4, 1.4]])
    quant = _fixed_quantizer(scale=1.0, zero_point=2, lo=0, hi=4)
    got = _run_fixed_grid(w0, x, x.clone(), alpha=0.0, beta=1.0, quant=quant, blocksize=1)
    expected = _oracle_quantize(
        w0, x, x.clone(), alpha=0.0, beta=1.0, quant=quant, damp_percent=0.01
    ).to(torch.float32)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    assert got[0].tolist() == pytest.approx([1.0, 2.0, 0.0], abs=1e-5)
    plain = _run_fixed_grid(w0, x, x.clone(), alpha=0.0, beta=0.0, quant=quant, blocksize=1)
    assert not torch.allclose(got, plain)


def test_rescomp_dead_column_is_neutralized():
    x = torch.tensor([[1.0, 2.0, 0.5], [0.0, 0.0, 0.0], [2.0, 1.0, 0.5]])
    f = x + torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    w0 = torch.tensor([[0.8, 1.5, 0.7], [-0.4, 2.0, -0.3]])
    quant = _fixed_quantizer(scale=1.0, zero_point=2, lo=0, hi=4)
    got = _run_fixed_grid(w0, x, f, alpha=1.0, beta=1.5, quant=quant, blocksize=1)
    assert torch.isfinite(got).all()
    assert torch.equal(got[:, 1], torch.zeros_like(got[:, 1]))


def _real_task(kind, weight, calibration, native, *, beta=0.0, blocksize=1):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(weight)
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native)]
    common = {
        "bits": 4,
        "group_size": -1,
        "sym": True,
        "desc_act": False,
        "act_group_aware": False,
        "damp_percent": 0.05,
        "damp_auto_increment": 0.0,
        "offload": OffloadConfig(enabled=False),
    }
    if kind == "gptq":
        task = GPTQ(named, QuantizeConfig(**common))
    elif kind == "gptaq":
        task = GPTAQ(named, QuantizeConfig(**common, gptaq=GPTAQConfig(alpha=1.0, device="cpu")))
    else:
        task = ResComp(
            named,
            QuantizeConfig(
                **common, rescomp=ResCompConfig(alpha=1.0, beta=beta, device="cpu")
            ),
        )
    task.quantizer.configure(perchannel=True)
    task.add_batch(calibration, None, batch_index=0)
    result = task.quantize(blocksize=blocksize)
    task.free()
    return result


@pytest.mark.parametrize("blocksize", [1, 2, 4])
def test_rescomp_beta_zero_is_bitwise_gptaq(blocksize):
    torch.manual_seed(11)
    weight = torch.randn(4, 8) / 4
    calibration = torch.randn(16, 8)
    native = calibration + 0.1 * torch.randn_like(calibration)
    reference = _real_task("gptaq", weight, calibration, native, blocksize=blocksize)
    candidate = _real_task("rescomp", weight, calibration, native, beta=0.0, blocksize=blocksize)
    for name, expected, actual in zip(("weight", "scales", "zeros", "g_idx"), reference, candidate):
        assert torch.equal(actual, expected), name


def test_rescomp_zero_coefficients_is_bitwise_gptq():
    torch.manual_seed(12)
    weight = torch.randn(4, 8) / 4
    calibration = torch.randn(16, 8)
    native = calibration + 0.1 * torch.randn_like(calibration)
    reference = _real_task("gptq", weight, calibration, native, blocksize=2)
    # ResComp(alpha=1, beta=0) is GPTAQ, not GPTQ; check the pure GPTQ path separately.
    task = ResComp(
        _named_layer(weight),
        QuantizeConfig(
            bits=4,
            group_size=-1,
            sym=True,
            desc_act=False,
            act_group_aware=False,
            damp_percent=0.05,
            damp_auto_increment=0.0,
            offload=OffloadConfig(enabled=False),
            rescomp=ResCompConfig(alpha=0.0, beta=0.0, device="cpu"),
        ),
    )
    task.quantizer.configure(perchannel=True)
    task.add_batch(calibration, None, batch_index=0)
    zero = task.quantize(blocksize=2)
    task.free()
    for name, expected, actual in zip(("weight", "scales", "zeros", "g_idx"), reference, zero):
        assert torch.equal(actual, expected), name


def test_rescomp_routed_expert_falls_back_to_gptq():
    torch.manual_seed(13)
    weight = torch.randn(4, 8) / 4
    calibration = torch.randn(16, 8)
    native = calibration + 0.1 * torch.randn_like(calibration)
    reference = _real_task("gptq", weight, calibration, native, blocksize=2)

    layer = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    named = _named_layer(weight, routed=True)
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    qcfg = QuantizeConfig(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.5, device="cpu"),
    )
    task = ResComp(named, qcfg)
    assert task._use_native_delta is False
    assert task.native_inps == []
    task.quantizer.configure(perchannel=True)
    task.add_batch(calibration, None, batch_index=0)
    candidate = task.quantize(blocksize=2)
    task.free()
    for name, expected, actual in zip(("weight", "scales", "zeros", "g_idx"), reference, candidate):
        assert torch.equal(actual, expected), name


@pytest.mark.parametrize(
    "ordering",
    [
        {"desc_act": True, "act_group_aware": False, "static_groups": False, "group_size": -1},
        {"desc_act": False, "act_group_aware": True, "static_groups": False, "group_size": 4},
        {"desc_act": True, "act_group_aware": False, "static_groups": True, "group_size": 4},
        {"desc_act": False, "act_group_aware": True, "static_groups": True, "group_size": 4},
    ],
)
def test_rescomp_ordering_block_invariance(ordering):
    torch.manual_seed(21)
    weight = torch.randn(4, 8) / 4
    calibration = torch.randn(16, 8)
    native = calibration + 0.1 * torch.randn_like(calibration)
    common = dict(
        bits=4,
        sym=True,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0, device="cpu"),
        **ordering,
    )

    def run(blocksize):
        named = _named_layer(weight)
        named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native)]
        task = ResComp(named, QuantizeConfig(**common))
        task.quantizer.configure(perchannel=True)
        task.add_batch(calibration, None, batch_index=0)
        result = task.quantize(blocksize=blocksize)
        task.free()
        return result

    reference = run(8)
    candidate = run(1)
    torch.testing.assert_close(candidate[0], reference[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(candidate[1], reference[1], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(candidate[2], reference[2], rtol=1e-6, atol=1e-6)
    assert torch.equal(candidate[3], reference[3])


def test_rescomp_low_sample_fallback():
    named = _named_layer(torch.randn(4, 8))
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    qcfg = QuantizeConfig(
        bits=4,
        group_size=8,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0, device="cpu"),
    )
    task = ResComp(named, qcfg)
    task.quantizer.configure(perchannel=True)
    result = task.quantize(blocksize=2)
    task.free()
    assert torch.isfinite(result[0]).all()
    assert result[5].startswith("fallback(rtn)")


def _require_two_cuda_devices():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("needs 2 visible CUDA devices")


@pytest.mark.parametrize("blocksize", [1, 2])
def test_rescomp_two_device_reduction(blocksize):
    _require_two_cuda_devices()
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    torch.manual_seed(31)
    weight = torch.randn(4, 16) / 4
    x0 = torch.randn(1, 3, 16, device=dev0)
    x1 = torch.randn(1, 5, 16, device=dev1)
    n0 = torch.randn(3, 16, device=dev0)
    n1 = torch.randn(5, 16, device=dev1)
    named = _named_layer(weight, device=dev0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, n0), (1, n1)]
    qcfg = QuantizeConfig(
        bits=4,
        group_size=8,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0, device="cpu"),
    )
    task = ResComp(named, qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(x0, None, batch_index=0)
    task.add_batch(x1, None, batch_index=1)
    assert set(task._gptaq_device_hessian) == {dev0, dev1}
    result = task.quantize(blocksize=blocksize)
    task.free()
    assert torch.isfinite(result[0]).all()
    assert result[0].shape == (4, 16)


def test_rescomp_hessian_oom_fallback_moves_w0(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm runtime")
    torch.manual_seed(41)
    weight = torch.randn(4, 16) / 4
    h = torch.randn(16, 16)
    h = h @ h.T + 0.1 * torch.eye(16)
    d = torch.randn(16, 16) * 0.05
    quant = _fixed_quantizer(scale=0.5, zero_point=4, lo=0, hi=7)
    failure_state = {"failed": False}

    def run(device, *, fail_triu=False):
        named = _named_layer(weight, device=device)
        named.state[NATIVE_INPUTS_STATE_KEY] = []
        qcfg = QuantizeConfig(
            bits=3,
            group_size=-1,
            sym=True,
            desc_act=False,
            act_group_aware=False,
            damp_percent=0.01,
            damp_auto_increment=0.0,
            offload=OffloadConfig(enabled=False),
            rescomp=ResCompConfig(alpha=0.0, beta=1.0, device="cpu"),
        )
        task = ResComp(named, qcfg)
        task.H = h.to(device)
        task.dXXT = d.to(device)
        task.nsamples = 64
        task._gptaq_batch_request_count = 64
        task.quantizer.configure(perchannel=True)
        task.quantizer.quantize = quant
        task.quantizer.scale = torch.tensor([[1.0]], device=device)
        task.quantizer.zero = torch.tensor([[0.0]], device=device)
        task._fit_weight_params = lambda *args, **kwargs: None
        if fail_triu:
            real_triu = torch.Tensor.triu

            def flaky_triu(tensor, *args, **kwargs):
                if tensor.is_cuda and not failure_state["failed"]:
                    failure_state["failed"] = True
                    raise RuntimeError("CUDA out of memory")
                return real_triu(tensor, *args, **kwargs)

            monkeypatch.setattr(torch.Tensor, "triu", flaky_triu)
        result = task.quantize(blocksize=2)
        task.free()
        return result

    reference = run("cpu")
    result = run("cuda", fail_triu=True)
    assert failure_state["failed"] is True
    assert result[0].device.type == "cuda"
    for expected, actual in zip(reference[:4], result[:4]):
        assert torch.equal(actual.cpu(), expected.cpu())


def test_rescomp_empty_batch_is_ignored():
    torch.manual_seed(14)
    named = _named_layer(torch.randn(4, 8), routed=True)
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    qcfg = QuantizeConfig(
        bits=4,
        group_size=8,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(device="cpu"),
    )
    task = ResComp(named, qcfg)
    assert task._use_native_delta is False
    task.quantizer.configure(perchannel=True)
    rows = torch.randn(3, 8)
    task.add_batch(rows, None)
    reference_H = task.H.clone()
    reference_dXXT = task.dXXT.clone() if task.dXXT is not None else None
    reference_samples = task.nsamples

    task.add_batch(torch.zeros(0, 8), None)

    assert task.nsamples == reference_samples == 3
    torch.testing.assert_close(task.H, reference_H, rtol=0, atol=0)
    if reference_dXXT is None:
        assert task.dXXT is None
    else:
        torch.testing.assert_close(task.dXXT, reference_dXXT, rtol=0, atol=0)
    task.free()


def test_rescomp_empty_active_batch_is_ignored():
    named = _named_layer(torch.randn(4, 8))
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, torch.empty(0, 8))]
    qcfg = QuantizeConfig(
        bits=4,
        group_size=8,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0, device="cpu"),
    )
    task = ResComp(named, qcfg)
    assert task._use_native_delta is True
    task.quantizer.configure(perchannel=True)

    task.add_batch(torch.empty(0, 8), None, batch_index=0)

    assert task.nsamples == 0
    assert task.H is None
    assert task.dXXT is None
    task.free()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rescomp_fixed_grid_on_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm runtime")
    quant = _fixed_quantizer(scale=0.5, zero_point=4, lo=0, hi=7)
    got = _run_fixed_grid(
        _SPEC_W0,
        _SPEC_X,
        _SPEC_F,
        alpha=1.0,
        beta=1.0,
        quant=quant,
        blocksize=2,
        device=device,
    )
    expected = _oracle_quantize(
        _SPEC_W0, _SPEC_X, _SPEC_F, alpha=1.0, beta=1.0, quant=quant, damp_percent=0.01
    ).to(device=device, dtype=torch.float32)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
