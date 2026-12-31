# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 solver settings, and `BestOf` choosing between them on held-out batches.

The EXL3 solve itself needs a GPU. These tests drive the real capture hooks,
argument builder and selection on the CPU; where a solve is needed, a small
damped error-feedback solver stands in for it.
"""

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import gptqmodel.looper.exllamav3_processor as processor_module
from gptqmodel import OffloadConfig
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_quantize
from gptqmodel.looper.exllamav3_processor import (
    EXL3Processor,
    build_exl3_quant_args,
    clone_exllamav3_config_for_module,
    prepare_exl3_hessian,
)
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.shared_input import build_shared_input_plan
from gptqmodel.quantization import (
    BestOf,
    CalibrationConfig,
    EXL3Config,
    GoldenSectionScaleSolverConfig,
    HeldOut,
    LDLQSolverConfig,
    QuantizeConfig,
)
from gptqmodel.quantization.exl3_solver import choose_exl3_solver, held_out_error


CPU = torch.device("cpu")
COLUMNS, ROWS = 128, 128  # EXL3's smallest supported projection
GRID = LDLQSolverConfig.grid(damping=(0.01, 0.1, 1.0))


# -- settings --------------------------------------------------------------


def test_default_arguments_are_the_released_constants():
    args = build_exl3_quant_args(EXL3Config(bits=3), bits=3, device=CPU)
    assert (args["sigma_reg"], args["seed"], args["scale_search"]) == (0.025, 787, (0.1, 1.9, 0.01))
    meta = EXL3Config(bits=3).to_dict()["meta"]
    assert "solver" not in meta and "scale_solver" not in meta


def test_per_module_rules_change_only_the_fields_they_name():
    config = EXL3Config(
        bits=3,
        solver=LDLQSolverConfig(damping=0.05, seed=11),
        scale_solver={"low": 0.2},
        dynamic={
            "+:.*down_proj": {"solver": {"damping": 0.1}, "scale_solver": {"high": 1.5}},
            "+:.*up_proj": {"solver": GRID},
        },
    )
    restored = QuantizeConfig.from_quant_config(json.loads(json.dumps(config.to_dict(), default=str)))
    for source in (config, restored):
        def resolve(name, source=source):
            return clone_exllamav3_config_for_module(source, f"model.layers.0.mlp.{name}")

        down = build_exl3_quant_args(resolve("down_proj"), bits=3, device=CPU)
        assert (down["sigma_reg"], down["seed"], down["scale_search"]) == (0.1, 11, (0.2, 1.5, 0.01))
        gate = build_exl3_quant_args(resolve("gate_proj"), bits=3, device=CPU)
        assert (gate["sigma_reg"], gate["seed"], gate["scale_search"]) == (0.05, 11, (0.2, 1.9, 0.01))
        assert resolve("up_proj").solver == GRID


def test_returning_to_the_defaults_clears_the_saved_setting():
    restored = QuantizeConfig.from_quant_config(EXL3Config(bits=3, solver={"damping": 0.1}).to_dict())
    restored.solver = LDLQSolverConfig()
    assert "solver" not in restored.to_dict()["meta"]


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: LDLQSolverConfig(damping=0.0), "above 0"),
        (lambda: LDLQSolverConfig(damping=float("nan")), "finite"),
        (lambda: LDLQSolverConfig(seed=-1), "seed"),
        (lambda: LDLQSolverConfig.grid(dampin=(1, 2)), "dampin"),
        (lambda: GoldenSectionScaleSolverConfig(low=2.0), "low < high"),
        (lambda: GoldenSectionScaleSolverConfig(tol=0.0), "tol"),
        (lambda: HeldOut(fraction=0.6), "at most 0.5"),
        (lambda: BestOf(LDLQSolverConfig()), "two candidates"),
        (lambda: BestOf(LDLQSolverConfig(), LDLQSolverConfig()), "listed twice"),
        (lambda: EXL3Config(bits=3, solver={"sigma": 1.0}), "sigma"),
        (lambda: EXL3Config(bits=3, dynamic={".*": {"solver": {"damping": -1.0}}}), "above 0"),
    ],
)
def test_invalid_settings_fail_when_the_config_is_built(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_a_solve_without_held_out_batches_rejects_best_of():
    with pytest.raises(ValueError, match="held-out"):
        build_exl3_quant_args(EXL3Config(bits=3, solver=GRID), bits=3, device=CPU)


def test_scale_search_uses_the_configured_range(monkeypatch):
    """Only the CUDA stream and the tile kernel are replaced; the search is real."""

    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(exl3_quantize, "get_quant_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda value: contextlib.nullcontext())
    tried = []

    def round_tiles(tiles, out, *args, **kwargs):
        out.copy_(tiles.round())

    monkeypatch.setattr(exl3_quantize, "_quantize_tiles_with_workspace", round_tiles)
    original_mul = torch.mul

    def record_scale(tiles, scale, **kwargs):
        tried.append(float(scale))
        return original_mul(tiles, scale, **kwargs)

    monkeypatch.setattr(torch, "mul", record_scale)
    weight = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))

    def search(**settings):
        tried.clear()
        config = EXL3Config(bits=3, scale_solver=settings or None)
        scale, _ = exl3_quantize.g_scale_gss(weight, False, build_exl3_quant_args(config, bits=3, device=CPU))
        return scale, list(tried)

    default_scale, default_tries = search()
    assert min(default_tries) < 1.0 < max(default_tries)
    scale, tries = search(low=0.5, high=0.9)
    assert 0.5 < min(tries) and max(tries) < 0.9 and 0.5 < scale < 0.9
    assert len(search(tol=0.1)[1]) < len(default_tries)
    # Without the argument (older direct callers) the released range applies.
    args = build_exl3_quant_args(EXL3Config(bits=3), bits=3, device=CPU)
    del args["scale_search"]
    assert exl3_quantize.g_scale_gss(weight, False, args)[0] == default_scale


# -- held-out selection ----------------------------------------------------


def _reference_solve(weight, hessian, damping, step=0.5):
    """Round input row by input row, feeding each error into the later rows."""

    size = hessian.shape[0]
    damped = hessian.double() + damping * hessian.diagonal().double().mean() * torch.eye(size)
    inverse = torch.linalg.inv(damped)
    factor = torch.linalg.cholesky(inverse, upper=True)
    work, quantized = weight.double().clone(), torch.empty_like(weight, dtype=torch.float64)
    for row in range(size):
        quantized[row] = (work[row] / step).round() * step
        error = (work[row] - quantized[row]) / factor[row, row]
        work[row + 1:] -= factor[row, row + 1:, None] * error
    return quantized.to(weight.dtype)


def _calibration(batches, rows=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mix = torch.randn(COLUMNS, COLUMNS, generator=generator) * torch.logspace(0, -2, COLUMNS)
    return [torch.randn(rows, COLUMNS, generator=generator) @ mix.T for _ in range(batches)]


@pytest.mark.parametrize("reverse", [False, True])
def test_choice_minimizes_the_error_on_batches_it_was_not_fitted_on(reverse):
    batches = _calibration(10)
    weight = torch.randn(COLUMNS, ROWS, generator=torch.Generator().manual_seed(1))
    held_out = torch.cat([batch for index, batch in enumerate(batches) if GRID.check.holds_out(index)])
    fitted = torch.cat([batch for index, batch in enumerate(batches) if not GRID.check.holds_out(index)])
    assert len(held_out) == 64 and len(fitted) == 256
    candidates = GRID.candidates[::-1] if reverse else GRID.candidates

    winner, scores = choose_exl3_solver(
        BestOf(*candidates),
        weight=weight,
        total=torch.cat(batches).T @ torch.cat(batches),
        held_out=held_out.T @ held_out,
        solve=lambda candidate, hessian: _reference_solve(weight, hessian, candidate.damping),
    )

    # Independent of Hessians: solve from the fitted rows, measure real outputs.
    expected = [
        float((held_out.double() @ (weight - _reference_solve(weight, fitted.T @ fitted, item.damping)).double())
              .square().sum())
        for item in candidates
    ]
    assert scores == pytest.approx(expected, rel=1e-3)
    assert len({round(score, 6) for score in scores}) == len(scores)
    assert winner == candidates[expected.index(min(expected))]


def test_ties_keep_the_first_candidate_and_failed_candidates_lose():
    weight, hessian = torch.ones(4, 4), torch.eye(4)

    def choose(solve):
        return choose_exl3_solver(GRID, weight=weight, total=2 * hessian, held_out=hessian, solve=solve)

    assert choose(lambda candidate, _: torch.zeros(4, 4))[0] == GRID.candidates[0]
    broken = torch.full((4, 4), float("nan"))
    winner, scores = choose(lambda candidate, _: broken if candidate.damping < 0.5 else torch.zeros(4, 4))
    assert winner == GRID.candidates[2] and scores[:2] == [float("inf")] * 2
    with pytest.raises(RuntimeError, match="no candidate"):
        choose(lambda candidate, _: broken)


def test_error_is_measured_across_every_output_column():
    generator = torch.Generator().manual_seed(2)
    inputs = torch.randn(9, 5, generator=generator)
    weight, quantized = torch.randn(2, 5, 2500, generator=generator)
    expected = float((inputs.double() @ (weight - quantized).double()).square().sum())
    assert held_out_error(weight, quantized, inputs.T @ inputs) == pytest.approx(expected, rel=1e-5)


# -- processor -------------------------------------------------------------

NAMES = ["self_attn.q", "self_attn.k"]


def _processor(config, batches):
    processor = EXL3Processor(tokenizer=None, qcfg=config, calibration=CalibrationConfig())
    processor.num_batches = len(batches)
    modules = {}
    for index, name in enumerate(NAMES):
        torch.manual_seed(index)
        layer = nn.Linear(COLUMNS, ROWS, bias=False)
        layer.target_device = CPU
        modules[name] = NamedModule(layer, name=name, full_name=f"model.layers.0.{name}", layer_index=0)
        processor.preprocess(modules[name])
    return processor, modules


def _feed(processor, modules, batches):
    hooks = {name: processor.pre_process_fwd_hook(name) for name in modules}
    for index, batch in enumerate(batches):
        processor._set_current_batch_index(index)
        for name, module in modules.items():
            hooks[name](module.module, (batch,), module.module(batch))
    processor._set_current_batch_index(None)


@pytest.mark.parametrize("shared", [False, True])
def test_processor_solves_each_module_with_its_held_out_winner(monkeypatch, shared):
    config = EXL3Config(bits=3, solver=GRID, offload=OffloadConfig(enabled=False))
    batches = _calibration(10, seed=3)
    processor, modules = _processor(config, batches)
    if shared:
        plan = build_shared_input_plan(
            ["model", "layers", "#", {"self_attn": ("q:0:in=x", "k:0:in=x")}], [NAMES]
        )
        model = SimpleNamespace(
            shared_input_plan=lambda **kwargs: plan, quantize_config=config, model=None
        )
        assert processor.begin_shared_input_capture(model, NAMES) == {NAMES[1]: NAMES[0]}
    _feed(processor, modules, batches)
    if shared:
        processor.end_shared_input_capture(NAMES)

    held_out = torch.cat([batches[4], batches[9]])
    fitted = torch.cat([batch for index, batch in enumerate(batches) if index not in (4, 9)])
    solved = []

    def fake_quantize(weight, H_data, quant_args, return_weight_q):
        assert return_weight_q
        torch.testing.assert_close(H_data["H"], fitted.T @ fitted, rtol=1e-4, atol=1e-4)
        assert H_data["count"] == len(fitted)
        solved.append(quant_args["sigma_reg"])
        return _reference_solve(weight, H_data["H"], quant_args["sigma_reg"]), 0.0, {}

    messages = []
    monkeypatch.setattr(processor_module, "quantize_exl3", fake_quantize)
    monkeypatch.setattr(processor_module.log, "info", messages.append)
    for name, module in modules.items():
        capture = processor.tasks[name]["capture"]
        weight = module.module.weight.detach().T.contiguous()
        before = weight.clone()
        total = prepare_exl3_hessian(capture, target_device=CPU, module_full_name=name)
        torch.testing.assert_close(total, torch.cat(batches).T @ torch.cat(batches), rtol=1e-4, atol=1e-4)
        assert capture.nsamples == sum(map(len, batches))

        winner, report = processor._choose_solver(
            module, processor.tasks[name]["qcfg"], capture,
            hessian=total, weight=weight, fallback_reason=None,
        )

        expected = [
            float((held_out @ (weight - _reference_solve(weight, fitted.T @ fitted, item.damping))).square().sum())
            for item in GRID.candidates
        ]
        assert winner == GRID.candidates[expected.index(min(expected))]
        assert [row["held_out_error"] for row in report["scores"]] == pytest.approx(expected, rel=1e-2)
        assert report["held_out_rows"] == len(held_out)
        assert f"`{module.full_name}` `BestOf` chose damping={winner.damping:g} " in messages[-1]
        assert all(f"damping={item.damping:g} seed=787: " in messages[-1] for item in GRID.candidates)
        assert torch.equal(weight, before), "a trial solve changed the weight the final solve reads"
    assert solved == [item.damping for item in GRID.candidates] * len(modules)


def test_a_fixed_solver_captures_no_second_hessian():
    processor, _ = _processor(EXL3Config(bits=3, offload=OffloadConfig(enabled=False)), _calibration(3))
    assert all(task["capture"].exl3_held_out is None for task in processor.tasks.values())


def test_too_few_batches_fail_before_calibration():
    with pytest.raises(ValueError, match="one calibration batch in 5, but this run has 4"):
        _processor(EXL3Config(bits=3, solver=GRID, offload=OffloadConfig(enabled=False)), _calibration(4))


def test_a_module_without_held_out_rows_uses_the_first_candidate(monkeypatch):
    batches = _calibration(5)
    processor, modules = _processor(EXL3Config(bits=3, solver=GRID, offload=OffloadConfig(enabled=False)), batches)
    _feed(processor, modules, batches[:4])  # nothing routed here in the held-out batch
    name = NAMES[0]
    monkeypatch.setattr(processor_module, "quantize_exl3", None)
    winner, report = processor._choose_solver(
        modules[name], processor.tasks[name]["qcfg"], processor.tasks[name]["capture"],
        hessian=torch.eye(COLUMNS), weight=torch.zeros(COLUMNS, ROWS), fallback_reason=None,
    )
    assert winner == GRID.candidates[0]
    assert report == {"scores": None, "held_out_rows": 0}
