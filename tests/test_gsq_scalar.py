# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import math

import pytest
import torch
from torch import nn

from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import GSQConfig, QuantizeConfig
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.gsq_scalar import (
    gsq_enabled_for,
    refine_affine_scalar,
    refine_gptq_scalar,
)


def test_gsq_config_round_trip_and_scope():
    config = QuantizeConfig(
        bits=4,
        group_size=16,
        gsq=GSQConfig(enabled=True, steps=3, modules=(r"q_proj$",)),
    )
    restored = QuantizeConfig.from_quant_config(config.to_dict())
    assert restored.gsq == config.gsq
    assert restored.gsq.modules == (r"q_proj$",)

    with pytest.raises(ValueError, match="mock quantization"):
        QuantizeConfig(bits=4, mock_quantization=True, gsq=GSQConfig(enabled=True))
    with pytest.raises(ValueError, match="checkpoint format"):
        QuantizeConfig(bits=4, format=FORMAT.MARLIN, gsq=GSQConfig(enabled=True))

    assert gsq_enabled_for(restored.gsq, "model.layers.0.self_attn.q_proj")
    assert not gsq_enabled_for(restored.gsq, "model.layers.0.self_attn.k_proj")

    dynamic = QuantizeConfig(
        bits=4, group_size=16,
        dynamic={r".*q_proj$": {"gsq": {"enabled": True, "steps": 2}}},
    )
    selected = clone_gptq_config_for_module(dynamic, "model.layers.0.self_attn.q_proj")
    unselected = clone_gptq_config_for_module(dynamic, "model.layers.0.self_attn.k_proj")
    assert selected.gsq.enabled and selected.gsq.steps == 2
    assert unselected.gsq is None


def test_gsq_refinement_chunks_rows_and_keeps_baseline_if_no_better_export():
    torch.manual_seed(11)
    target = torch.randn(5, 8, dtype=torch.float16)
    scales = torch.full((5, 2), 0.25, dtype=torch.float16)
    zeros = torch.full_like(scales, 8)
    groups = torch.arange(8, dtype=torch.int32) // 4
    codes = (target / scales[:, groups] + zeros[:, groups]).round().clamp(0, 15)
    baseline = scales[:, groups] * (codes - zeros[:, groups])
    x = torch.randn(18, 8)
    hessian = x.T @ x
    result = refine_gptq_scalar(
        baseline, scales, zeros, groups,
        target=target, hessian=hessian, bits=4,
        config=GSQConfig(enabled=True, steps=3, candidates=5, learn_scales=True,
                         max_candidate_bytes=8 * 5 * 4 * 2),
    )
    assert result.weight.shape == baseline.shape
    assert result.scales.shape == scales.shape
    assert result.after <= result.before + 1e-7
    assert len(result.history) == 4
    assert torch.equal(result.g_idx, groups)
    assert torch.equal(result.zeros, zeros)


def test_gsq_rank_deficient_hessian():
    target = torch.tensor([[0.15, -0.20, 0.35, 0.10]], dtype=torch.float16)
    scales = torch.full((1, 1), 0.1, dtype=torch.float16)
    zeros = torch.full_like(scales, 8)
    groups = torch.zeros(4, dtype=torch.int32)
    baseline = torch.zeros_like(target)
    inputs = torch.tensor([[1.0, 2.0, 1.0, 0.0], [2.0, 4.0, 2.0, 0.0]])
    hessian = inputs.T @ inputs
    result = refine_gptq_scalar(
        baseline, scales, zeros, groups,
        target=target, hessian=hessian, bits=4,
        config=GSQConfig(enabled=True, steps=4, candidates=4),
    )
    assert math.isfinite(result.after)
    assert result.after <= result.before


def test_gsq_moves_integer_codes_when_reconstruction_improves():
    baseline = torch.zeros((1, 4), dtype=torch.float16)
    scales = torch.full((1, 1), 0.1, dtype=torch.float16)
    zeros = torch.full_like(scales, 8)
    groups = torch.zeros(4, dtype=torch.int32)
    target = torch.tensor([[0.35, -0.15, 0.50, -0.20]], dtype=torch.float16)
    result = refine_gptq_scalar(
        baseline, scales, zeros, groups,
        target=target, hessian=torch.eye(4), bits=4,
        config=GSQConfig(enabled=True, steps=30, candidates=16, seed=7),
    )
    assert result.after < result.before
    assert not torch.equal(result.weight, baseline)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("desc_act,group_size", [(False, 16), (True, 16), (False, -1)])
def test_gsq_gptq_pack_and_reconstruction(bits, desc_act, group_size):
    torch.manual_seed(20 + bits)
    layer = nn.Linear(32, 32, bias=False, dtype=torch.float16).eval()
    target = layer.weight.detach().float().clone()
    config = QuantizeConfig(
        bits=bits, group_size=group_size, desc_act=desc_act,
        act_group_aware=False if group_size == -1 else None,
        gsq=GSQConfig(enabled=True, steps=2, candidates=4, learn_scales=True,
                      max_candidate_bytes=32 * 4 * 4 * 8),
    )
    gptq = GPTQ(layer, qcfg=config)
    gptq.quantizer.configure(perchannel=True)
    activations = torch.randn(1, 64, 32, dtype=torch.float16)
    gptq.add_batch(activations, None)
    hessian = gptq.finalize_hessian().float().clone()
    quantized, scales, zeros, groups, *_ = gptq.quantize(blocksize=32)
    diagnostics = gptq.gsq_diagnostics
    assert diagnostics["after"] <= diagnostics["before"] + 1e-7

    with torch.no_grad():
        layer.weight.copy_(quantized)
    packed = TorchLinear(
        bits=bits, group_size=group_size, sym=config.sym, desc_act=config.desc_act,
        in_features=32, out_features=32, format=config.format,
    )
    packed.pack_original(layer.cpu(), scales.cpu(), zeros.cpu(), groups.cpu())
    decoded = packed.dequantize_weight().T.float()
    error = decoded - target
    energy = ((target @ torch.linalg.cholesky(hessian)).square().sum()).item()
    measured = (error @ hessian * error).sum().item() / energy
    assert math.isclose(measured, diagnostics["after"], rel_tol=2e-2, abs_tol=2e-4)


def test_gsq_disabled_matches_original_gptq():
    torch.manual_seed(42)
    layer = nn.Linear(16, 16, bias=False, dtype=torch.float16).eval()
    samples = torch.randn(1, 32, 16, dtype=torch.float16)
    outputs = []
    for gsq in (None, GSQConfig(enabled=False)):
        gptq = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=16, gsq=gsq))
        gptq.quantizer.configure(perchannel=True)
        gptq.add_batch(samples, None)
        outputs.append(gptq.quantize(blocksize=16))
    for left, right in zip(outputs[0][:4], outputs[1][:4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_gsq_weight_replays_in_inference_mode():
    with torch.inference_mode():
        layer = nn.Linear(16, 16, bias=False, dtype=torch.float16).eval()
        inputs = torch.randn(1, 32, 16, dtype=torch.float16)
    hooked = HookedLinear.from_linear(layer)
    gptq = GPTQ(
        hooked,
        qcfg=QuantizeConfig(
            bits=4, group_size=16,
            gsq=GSQConfig(enabled=True, steps=2, candidates=4),
        ),
    )
    gptq.quantizer.configure(perchannel=True)
    gptq.add_batch(inputs, None)
    weight, *_ = gptq.quantize(blocksize=16)
    assert weight.is_inference()
    hooked.weight.data = weight
    with torch.inference_mode():
        assert hooked(inputs).shape == (1, 32, 16)


def _packed_codes(weight, scales, zeros, g_idx, bits):
    scale = scales.float()[:, g_idx]
    return ((weight.float() + zeros.float()[:, g_idx] * scale) / scale).round().clamp(0, 2**bits - 1)


def _hessian_metric(weight, target, hessian):
    factor = torch.linalg.cholesky((hessian.float() + hessian.float().T) * 0.5)
    error = (weight.float() - target.float()) @ factor
    teacher = target.float() @ factor
    return (error.square().sum() / teacher.square().sum()).item()


def test_gsq_moves_codes_away_from_a_gptq_local_optimum():
    """#4592: the initializer is a local optimum of the same Gram.

    A GPTQ weight is already optimal for its own codes, so a refiner that only
    follows the relaxed code expectation returns it unchanged. The hard search
    has to leave that point and lower the exported score.
    """

    torch.manual_seed(4592)
    rows, columns, bits, group_size = 24, 32, 4, 8
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.mul_(0.5)
    config = QuantizeConfig(bits=bits, group_size=group_size, gsq=None)
    gptq = GPTQ(layer, qcfg=config)
    gptq.quantizer.configure(perchannel=True)
    samples = torch.randn(1, 96, columns, dtype=torch.float16)
    for sample in samples:
        gptq.add_batch(sample, None)
    hessian = gptq.finalize_hessian().float().clone()
    weight, scales, zeros, groups, *_ = gptq.quantize(blocksize=32)

    result = refine_gptq_scalar(
        weight, scales, zeros, groups.to(torch.int32), target=layer.weight.detach().float(),
        bits=bits, hessian=hessian,
        config=GSQConfig(enabled=True, steps=8, candidates=5, seed=3),
    )

    assert result.after < result.before
    assert not torch.equal(result.weight, weight)
    codes = _packed_codes(result.weight, result.scales, result.zeros, result.g_idx.int(), bits)
    assert _hessian_metric(result.weight, layer.weight, hessian) <= result.after * (1 + 1e-3)
    assert torch.equal(codes, _packed_codes(
        result.weight, result.scales, result.zeros, result.g_idx.int(), bits))


def test_gsq_accepts_per_row_and_keeps_worse_rows_at_the_initializer():
    """A chunk is accepted row by row, not as one all-or-nothing block."""

    torch.manual_seed(7)
    rows, columns, bits = 12, 16, 4
    groups = (torch.arange(columns) // 4).to(torch.int32)
    scales = torch.full((rows, columns // 4), 0.1, dtype=torch.float16)
    zeros = torch.full_like(scales, 8)
    target = torch.randn(rows, columns, dtype=torch.float16) * 0.4
    # One row is already exact at the initializer; its codes must not move.
    target[0] = 0.0
    weight = scales.float()[:, groups] * (
        target.float() / scales.float()[:, groups]
    ).round().clamp(0, 2**bits - 1)

    result = refine_gptq_scalar(
        weight, scales, zeros, groups, target=target, bits=bits,
        hessian=torch.eye(columns),
        config=GSQConfig(enabled=True, steps=6, candidates=5, seed=11),
    )

    assert result.after <= result.before
    assert torch.equal(result.weight[0], weight[0])


def test_gsq_does_not_accept_a_worse_export():
    """The relaxed phase may never ship a worse hard export."""

    torch.manual_seed(5)
    columns, bits = 8, 4
    groups = torch.zeros(columns, dtype=torch.int32)
    scales = torch.full((1, 1), 0.5, dtype=torch.float16)
    zeros = torch.full_like(scales, 8)
    target = torch.tensor([[3.7, -3.7, 3.7, -3.7, 3.7, -3.7, 3.7, -3.7]], dtype=torch.float16)
    weight = torch.zeros_like(target)

    result = refine_gptq_scalar(
        weight, scales, zeros, groups, target=target, bits=bits,
        hessian=torch.eye(columns),
        config=GSQConfig(enabled=True, steps=3, candidates=4),
    )

    assert result.after <= result.before


def test_gsq_history_matches_the_configured_step_budget():
    torch.manual_seed(13)
    columns, rows, bits = 8, 3, 4
    groups = torch.zeros(columns, dtype=torch.int32)
    scales = torch.full((rows, 1), 0.2, dtype=torch.float16)
    zeros = torch.full_like(scales, 8)
    target = torch.randn(rows, columns, dtype=torch.float16)
    weight = torch.zeros_like(target)
    config = GSQConfig(enabled=True, steps=5, candidates=4)

    result = refine_gptq_scalar(
        weight, scales, zeros, groups, target=target, bits=bits,
        hessian=torch.eye(columns), config=config,
    )

    assert len(result.history) == config.steps + 1
    assert result.history[0] == pytest.approx(result.before)
    assert result.after <= result.before


def test_gsq_hard_search_score_matches_the_packed_export():
    """The reported ``after`` must be measurable on the packed checkpoint."""

    torch.manual_seed(21)
    rows, columns, bits, group_size = 10, 24, 4, 6
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16)
    samples = torch.randn(1, 64, columns, dtype=torch.float16)
    gptq = GPTQ(layer, qcfg=QuantizeConfig(bits=bits, group_size=group_size))
    gptq.quantizer.configure(perchannel=True)
    for sample in samples:
        gptq.add_batch(sample, None)
    hessian = gptq.finalize_hessian().float().clone()
    weight, scales, zeros, groups, *_ = gptq.quantize(blocksize=24)

    result = refine_gptq_scalar(
        weight, scales, zeros, groups.to(torch.int32), target=layer.weight.detach().float(),
        bits=bits, hessian=hessian,
        config=GSQConfig(enabled=True, steps=6, candidates=5),
        scale_dtype=scales.dtype,
    )

    codes = ((result.weight.float() + result.zeros.float()[:, result.g_idx] * result.scales.float()[:, result.g_idx])
             / result.scales.float()[:, result.g_idx]).round().clamp(0, 2**bits - 1)
    decoded = result.scales.float()[:, result.g_idx] * (codes - result.zeros.float()[:, result.g_idx])
    measured = _hessian_metric(decoded, layer.weight, hessian)
    assert measured == pytest.approx(result.after, rel=2e-4, abs=2e-6)


def _unrepresentable_endpoint_fixture(columns=16):
    """A finite FP16 grid whose negative endpoint reconstructs ``-65536``."""
    scale = torch.tensor([[8192.0]], dtype=torch.float16)
    zero = torch.tensor([[8.0]], dtype=torch.float16)
    groups = torch.zeros(columns, dtype=torch.int32)
    weight = torch.full((1, columns), -57344.0, dtype=torch.float16)
    target = torch.full((1, columns), -62000.0, dtype=torch.float32)
    config = GSQConfig(
        enabled=True, steps=60, candidates=16, seed=7, learning_rate=0.1,
        temperature_start=1.0, temperature_end=0.05, learn_scales=False,
    )
    return scale, zero, groups, weight, target, config


def test_gsq_scalar_never_accepts_a_reconstruction_outside_the_replay_dtype():
    """A code that narrows to ``-inf`` must not win on its FP32 score.

    ``scale=8192, zero=8`` makes code 0 reconstruct ``-65536``: finite in
    FP32 but ``-inf`` in FP16, where the packer recovers code 0 from it. The
    target is closer to that endpoint than to the baseline code 1, so an
    unguarded search accepts the narrowed ``-inf`` candidate. Both scalar
    refiners must keep the finite initializer.
    """

    scale, zero, groups, weight, target, config = _unrepresentable_endpoint_fixture()
    baseline = weight.float()
    endpoint = scale.float() * (0.0 - zero.float())
    baseline_error = (baseline - target).square().sum()
    endpoint_error = (endpoint - target).square().sum()
    # Trigger: the unrepresentable endpoint is finite in FP32, becomes -inf in
    # the replay dtype, and scores better than the baseline.
    assert torch.isfinite(endpoint).all()
    assert not torch.isfinite(endpoint.to(weight.dtype)).all()
    assert endpoint_error < baseline_error

    affine = refine_affine_scalar(
        weight, scale, zero, groups, target=target, bits=4, config=config,
        hessian=torch.ones(weight.shape[1]), packing="gptq", scale_dtype=torch.float16,
    )
    assert torch.isfinite(affine.weight).all()
    assert torch.equal(affine.weight, weight)
    assert affine.after <= affine.before

    gptq = refine_gptq_scalar(
        weight, scale, zero, groups, target=target, bits=4, config=config,
        hessian=torch.eye(weight.shape[1]), scale_dtype=torch.float16,
    )
    assert torch.isfinite(gptq.weight).all()
    assert torch.equal(gptq.weight, weight)
    assert gptq.after <= gptq.before


def test_gsq_scalar_keeps_a_finite_initializer_at_the_grid_endpoint():
    """A finite initializer whose own recovered code overflows stays finite."""

    scale, zero, groups, _, target, config = _unrepresentable_endpoint_fixture()
    weight = torch.full((1, 16), -65504.0, dtype=torch.float16)
    # The grid recovers code 0 from this finite weight; its FP32 decode is
    # -65536 and narrows to -inf. The initializer itself must be returned.
    result = refine_gptq_scalar(
        weight, scale, zero, groups, target=target, bits=4, config=config,
        hessian=torch.eye(weight.shape[1]), scale_dtype=torch.float16,
    )
    assert torch.isfinite(result.weight).all()
    assert torch.equal(result.weight, weight)
    assert result.after <= result.before


def test_gsq_scalar_refiners_keep_a_finite_replay_at_the_grid_endpoint():
    """Both scalar refiners reject the wide-only endpoint on the same grid.

    Code 0 decodes to ``-65536`` in FP32 and ``-inf`` in the FP16 replay, and
    it really would improve the wide score, so the endpoint cannot be selected
    just because its un-narrowed objective is better.  The finite ``-65504``
    initializer is a separate case: its own recovered code overflows but the
    tensor the packer receives is finite, so it must be kept verbatim.
    """

    scale, zero, groups, weight, target, config = _unrepresentable_endpoint_fixture()
    wide_baseline = scale.float() * (1.0 - zero.float())
    wide_endpoint = scale.float() * (0.0 - zero.float())
    baseline_error = (wide_baseline - target).square().sum()
    endpoint_error = (wide_endpoint - target).square().sum()
    # Trigger: code 0 improves the wide score while narrowing to -inf.
    assert endpoint_error < baseline_error
    assert torch.equal(weight.float(), wide_baseline.expand_as(weight))

    def affine(candidate):
        return refine_affine_scalar(
            candidate, scale, zero, groups, target=target, bits=4, config=config,
            hessian=torch.ones(candidate.shape[1]), packing="gptq",
            scale_dtype=torch.float16,
        )

    def gptq(candidate):
        return refine_gptq_scalar(
            candidate, scale, zero, groups, target=target, config=config,
            hessian=torch.eye(candidate.shape[1]), bits=4,
            scale_dtype=torch.float16,
        )

    for refine in (affine, gptq):
        result = refine(weight)
        assert torch.isfinite(result.weight).all()
        assert torch.equal(result.weight, weight)
        assert result.after <= result.before

    exact = torch.full_like(weight, -65504.0)
    for refine in (affine, gptq):
        result = refine(exact)
        assert torch.isfinite(result.weight).all()
        assert torch.equal(result.weight, exact)
        assert result.after <= result.before


def _gptq_pack(weight, scales, zeros, g_idx, bits, group_size):
    """Pack a returned GSQ export with the actual GPTQ packer."""

    rows, columns = weight.shape
    source = nn.Linear(columns, rows, bias=False, dtype=weight.dtype)
    with torch.no_grad():
        source.weight.copy_(weight)
    module = TorchLinear(
        bits=bits, group_size=group_size, sym=True, desc_act=False,
        in_features=columns, out_features=rows, bias=False,
    )
    module.pack_original(source, scales, zeros, g_idx)
    return module


def _unpack_gptq(module, columns, bits):
    """Read every code from the packed GPTQ layout independently."""

    words = module.qweight.long()
    pack = 32 // bits
    mask = (1 << bits) - 1
    codes = torch.empty((words.shape[1], columns), dtype=torch.float32)
    for column in range(columns):
        codes[:, column] = (
            words[column // pack] >> (bits * (column % pack))
        ) & mask
    return codes


def _gptq_packed_objective(module, codes, zeros, g_idx, target, hessian):
    """Measure the checkpoint objective from packed codes and stored scales."""

    stored = module.scales.float().T
    group = g_idx.long()
    decoded = stored[:, group] * (codes - zeros.float()[:, group])
    return _hessian_metric(decoded, target, hessian)


def _affine_gptq_export_fixture(rows):
    """A grid whose FP32 source scale does not survive FP16 storage."""

    columns = 16
    scale32 = torch.tensor(0.10000000149011612, dtype=torch.float32)
    scale16 = scale32.to(torch.float16).float()
    scales = scale32.expand(rows, 1).clone()
    zeros = torch.full_like(scales, 8)
    groups = torch.zeros(columns, dtype=torch.int32)
    # 1.5 * scale16 is off the stored grid; the packer recovers code 9 and
    # decodes scale16. 2.5 * scale16 really can move to code 11.
    weight = torch.stack([
        torch.full((columns,), 1.5 * scale16),
        torch.full((columns,), 2.5 * scale16),
    ][:rows])
    target = torch.stack([
        torch.full((columns,), scale16),
        torch.full((columns,), 3.5 * scale16),
    ][:rows])
    config = GSQConfig(
        enabled=True, steps=8, candidates=4, seed=1, learn_scales=False,
        learning_rate=0.05,
    )
    return weight, scales, zeros, groups, target, config, scale16


def test_gsq_affine_gptq_packed_export_matches_after_with_a_wide_scale():
    """The affine refiner reports the objective of its packed GPTQ export.

    The source scale does not survive FP16 storage, so the checkpoint recovery
    (FP32 source scale) and decode (FP16 stored scale) use different grids.
    """

    weight, scales, zeros, groups, target, config, _ = _affine_gptq_export_fixture(1)
    result = refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=config,
        hessian=torch.eye(weight.shape[1]), packing="gptq",
        scale_dtype=torch.float16,
    )
    module = _gptq_pack(
        result.weight, result.scales, result.zeros, result.g_idx, 4, -1,
    )
    codes = _unpack_gptq(module, weight.shape[1], 4)
    measured = _gptq_packed_objective(
        module, codes, result.zeros, result.g_idx, target, torch.eye(weight.shape[1]),
    )
    assert result.after == pytest.approx(measured, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("budget", [None, 1])
def test_gsq_affine_gptq_packed_export_matches_after_and_chunking(budget):
    """The packed objective must agree with ``after`` under either row budget."""

    weight, scales, zeros, groups, target, config, _ = _affine_gptq_export_fixture(2)
    columns = weight.shape[1]
    if budget is not None:
        # Four candidates * 16 columns * 4 bytes = one row per candidate chunk.
        config = GSQConfig(
            enabled=True, steps=config.steps, candidates=config.candidates,
            seed=config.seed, learn_scales=False, learning_rate=config.learning_rate,
            max_candidate_bytes=budget * columns * 4 * config.candidates,
        )
    result = refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=config,
        hessian=torch.eye(columns), packing="gptq", scale_dtype=torch.float16,
    )
    module = _gptq_pack(
        result.weight, result.scales, result.zeros, result.g_idx, 4, -1,
    )
    codes = _unpack_gptq(module, columns, 4)
    measured = _gptq_packed_objective(
        module, codes, result.zeros, result.g_idx, target, torch.eye(columns),
    )
    assert result.after == pytest.approx(measured, rel=1e-6, abs=1e-6)
    assert result.after <= result.before


def _gptq_scalar_boundary_fixture():
    """A GPTQ grid with an off-grid row and a row that really can move."""

    columns = 16
    scale32 = torch.tensor(0.10000000149011612, dtype=torch.float32)
    scale16 = scale32.to(torch.float16).float()
    scales = scale32.expand(2, 1).clone()
    zeros = torch.full_like(scales, 8)
    groups = torch.zeros(columns, dtype=torch.int32)
    weight = torch.stack([
        torch.full((columns,), 1.5 * scale16),
        torch.full((columns,), 2.5 * scale16),
    ]).to(torch.float16)
    target = torch.stack([
        # The export the old FP16 recovery called exact: code 10 -> 2*scale16.
        torch.full((columns,), 2.0 * scale16),
        torch.full((columns,), 3.5 * scale16),
    ])
    return weight, scales, zeros, groups, target


def test_gsq_gptq_packed_export_matches_after_and_chunking():
    """The GPTQ scalar refiner's ``after`` is measurable on its packed export.

    The first row starts off the stored grid, so its packed export is a real
    candidate; the second row can move to a better code.  Both row budgets must
    reach the same export and report its measured objective.
    """

    weight, scales, zeros, groups, target = _gptq_scalar_boundary_fixture()
    columns = weight.shape[1]
    hessian = torch.eye(columns)
    configs = (
        GSQConfig(enabled=True, steps=8, candidates=5),
        GSQConfig(
            enabled=True, steps=8, candidates=5,
            max_candidate_bytes=5 * columns * 4,
        ),
    )
    results = []
    for config in configs:
        result = refine_gptq_scalar(
            weight, scales, zeros, groups, target=target, bits=4,
            hessian=hessian, config=config, scale_dtype=torch.float16,
        )
        module = _gptq_pack(
            result.weight, result.scales, result.zeros, result.g_idx, 4, -1,
        )
        codes = _unpack_gptq(module, columns, 4)
        measured = _gptq_packed_objective(
            module, codes, result.zeros, result.g_idx, target, hessian,
        )
        assert result.after == pytest.approx(measured, rel=1e-6, abs=1e-6)
        assert result.after < result.before
        results.append(result)
    # The search is deterministic, so one row per candidate chunk must reach
    # the same packed export as both rows in one chunk.
    torch.testing.assert_close(results[0].weight, results[1].weight, rtol=0, atol=0)
    torch.testing.assert_close(results[0].scales, results[1].scales, rtol=0, atol=0)
    assert results[0].after == pytest.approx(results[1].after, rel=1e-6, abs=1e-6)


def test_gsq_gptq_keeps_the_initializer_verbatim_when_no_trial_wins():
    """An off-grid initializer whose export is exact must not be re-decoded.

    ``1.5 * scale16`` is not a checkpoint value (and narrows to the adjacent
    FP16 value), but the packer recovers code 9 from it and the stored FP16
    decode is exactly ``scale16``.  The initializer's export objective is zero,
    so no trial can improve it; the returned replay must be the finite
    initializer tensor, not a regenerated decode of its recovered code.
    """

    weight, scales, zeros, groups, _ = _gptq_scalar_boundary_fixture()
    scale16 = scales.flatten()[0].to(torch.float16).float()
    weight = weight[:1]
    scales = scales[:1]
    zeros = zeros[:1]
    target = torch.full_like(weight, scale16)
    result = refine_gptq_scalar(
        weight, scales, zeros, groups, target=target, bits=4,
        hessian=torch.eye(weight.shape[1]),
        config=GSQConfig(enabled=True, steps=2, candidates=4, learn_scales=False),
        scale_dtype=torch.float16,
    )
    assert result.before == 0.0
    assert result.after == 0.0
    assert torch.equal(result.weight, weight)

    module = _gptq_pack(
        result.weight, result.scales, result.zeros, result.g_idx, 4, -1,
    )
    codes = _unpack_gptq(module, weight.shape[1], 4)
    measured = _gptq_packed_objective(
        module, codes, result.zeros, result.g_idx, target, torch.eye(weight.shape[1]),
    )
    assert measured == pytest.approx(result.after, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gsq_learns_same_stored_scale_under_small_finite_gram(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    centered = torch.tensor([[-3, -2, -1, 0, 0, 1, 2, 3]], device=device, dtype=torch.float32)
    source = (centered * 0.125).half()
    target = (centered * 0.1328125).half()
    group = torch.zeros(8, device=device, dtype=torch.int32)
    zero = torch.full((1, 1), 8.0, device=device)
    config = GSQConfig(enabled=True, steps=2, candidates=4, learn_scales=True)

    for power in (0, -30):
        metric = torch.eye(8, device=device) * 2.0**power
        projected = centered.double() @ metric.double()
        expected_scale = (projected * target).sum() / (projected * centered).sum()
        result = refine_gptq_scalar(
            source, torch.full((1, 1), 0.125, device=device), zero, group,
            target=target, hessian=metric, config=config, bits=4,
        )
        torch.testing.assert_close(result.scales.double().squeeze(), expected_scale, rtol=0, atol=0)
        torch.testing.assert_close(result.weight, target, rtol=0, atol=0)
        assert result.after == 0.0
