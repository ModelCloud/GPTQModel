# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Calibration-dead columns must not set fitted grids (#11252)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.tesseraq_processor import TesseraQProcessor
from gptqmodel.quantization.cdquant import CDQuant, solve_cdquant_weight
from gptqmodel.quantization.config import (
    CDQuantConfig,
    QuantEaseConfig,
    SignRoundConfig,
    TesseraQConfig,
)
from gptqmodel.quantization.quantease import QuantEase
from gptqmodel.quantization.recast import (
    finalize_recast_quantization,
    initialize_recast_grid,
)
from gptqmodel.quantization.signround import SignRound, signround_train
from gptqmodel.quantization.tesseraq import build_grid


_DEAD = 1000.0


def _fixture():
    weight = torch.randn(
        4, 8, generator=torch.Generator().manual_seed(20261229)
    ) * 0.1
    inputs = torch.randn(
        32, 8, generator=torch.Generator().manual_seed(20261229)
    )
    inputs[:, 0] = 0.0
    return weight, inputs


def _with_dead_weight(weight: torch.Tensor, value: float) -> torch.Tensor:
    result = weight.clone()
    result[:, 0] = value
    return result


def _active_mse(decoded: torch.Tensor, weight: torch.Tensor, inputs: torch.Tensor) -> float:
    error = decoded[:, 1:].float() - weight[:, 1:].float()
    return (inputs[:, 1:] @ error.T).square().mean().item()


def _run_quantease(weight, inputs, *, desc_act, damp_percent=0.0):
    layer = nn.Linear(8, 4, bias=False)
    layer.weight.data.copy_(weight)
    solver = QuantEase(
        layer,
        qcfg=QuantEaseConfig(
            bits=4,
            group_size=-1,
            sym=False,
            desc_act=desc_act,
            rounds=4,
            relax_projection=False,
            damp_percent=damp_percent,
            offload=OffloadConfig(enabled=False),
            mse=0.0,
        ),
    )
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(inputs, None)
    return solver.quantize()


@pytest.mark.parametrize("desc_act", [False, True])
def test_quantease_dead_column_does_not_set_group_grid(desc_act):
    weight, inputs = _fixture()
    bad = _run_quantease(_with_dead_weight(weight, _DEAD), inputs, desc_act=desc_act)
    neutral = _run_quantease(_with_dead_weight(weight, 0.0), inputs, desc_act=desc_act)

    assert bad[1].max().item() < 0.1
    torch.testing.assert_close(bad[1].float(), neutral[1].float(), rtol=0, atol=0)
    torch.testing.assert_close(bad[2].float(), neutral[2].float(), rtol=0, atol=0)
    torch.testing.assert_close(bad[0].float(), neutral[0].float(), rtol=0, atol=0)
    assert _active_mse(bad[0], weight, inputs) == pytest.approx(
        _active_mse(neutral[0], weight, inputs), rel=1e-6, abs=1e-10
    )


def test_quantease_dead_column_damping_uses_live_diagonal_mean():
    weight, inputs = _fixture()
    bad = _run_quantease(
        _with_dead_weight(weight, _DEAD), inputs, desc_act=False, damp_percent=0.1
    )
    neutral = _run_quantease(
        _with_dead_weight(weight, 0.0), inputs, desc_act=False, damp_percent=0.1
    )

    assert bad[1].max().item() < 0.1
    torch.testing.assert_close(bad[1].float(), neutral[1].float(), rtol=0, atol=0)
    torch.testing.assert_close(bad[0].float(), neutral[0].float(), rtol=0, atol=0)


def test_cdquant_dead_column_does_not_set_owc_grid():
    weight, inputs = _fixture()
    hessian = inputs.T @ inputs
    bad = solve_cdquant_weight(
        _with_dead_weight(weight, _DEAD), hessian, bits=4, group_size=8
    )
    neutral = solve_cdquant_weight(
        _with_dead_weight(weight, 0.0), hessian, bits=4, group_size=8
    )

    assert bad.scales.max().item() < 0.1
    torch.testing.assert_close(bad.scales, neutral.scales, rtol=0, atol=0)
    torch.testing.assert_close(
        bad.quantized_weight[:, 1:].float(),
        neutral.quantized_weight[:, 1:].float(),
        rtol=0,
        atol=0,
    )
    assert _active_mse(bad.quantized_weight, weight, inputs) == pytest.approx(
        _active_mse(neutral.quantized_weight, weight, inputs), rel=1e-6, abs=1e-10
    )


def test_cdquant_quantize_weight_dead_column_does_not_set_owc_grid():
    weight, inputs = _fixture()
    hessian = inputs.T @ inputs
    layer = nn.Linear(8, 4, bias=False)
    layer.weight.data.copy_(_with_dead_weight(weight, _DEAD))
    task = CDQuant(layer, CDQuantConfig(bits=4, group_size=8, offload=OffloadConfig(enabled=False)))
    task.nsamples = inputs.shape[0]
    task.fallback = None
    result, _ = task.quantize_weight(_with_dead_weight(weight, _DEAD), hessian)

    assert result.scales.max().item() < 0.1


def test_recast_dead_channel_does_not_set_grid_range():
    weight, inputs = _fixture()
    energy = inputs.square().mean(dim=0)
    bad = initialize_recast_grid(
        _with_dead_weight(weight, _DEAD), energy, bits=4, group_size=8, mode="signed"
    )
    neutral = initialize_recast_grid(
        _with_dead_weight(weight, 0.0), energy, bits=4, group_size=8,
        mode="signed",
    )

    assert bad.scales.max().item() < 0.1
    torch.testing.assert_close(bad.scales, neutral.scales, rtol=0, atol=0)
    torch.testing.assert_close(bad.zeros, neutral.zeros, rtol=0, atol=0)
    torch.testing.assert_close(bad.codes, neutral.codes, rtol=0, atol=0)


@pytest.mark.parametrize("quantizer", ["rtn", "gptq"])
def test_recast_finalize_neutralizes_dead_channel_codes(quantizer):
    weight, inputs = _fixture()
    energy = inputs.square().mean(dim=0)
    dead_columns = energy <= 0
    bad_weight = _with_dead_weight(weight, _DEAD)
    grid = initialize_recast_grid(
        bad_weight, energy, bits=4, group_size=8, mode="signed"
    )
    result = finalize_recast_quantization(
        bad_weight,
        grid.scales,
        grid.zeros,
        bits=4,
        group_size=8,
        mode="signed",
        quantizer=quantizer,
        hessian=inputs.T @ inputs if quantizer == "gptq" else None,
        dead_columns=dead_columns,
    )

    assert torch.count_nonzero(result.quantized_weight[:, 0]) == 0
    assert result.scales.max().item() < 0.1
    assert _active_mse(result.quantized_weight, weight, inputs) < 5e-4


def test_signround_train_dead_column_does_not_set_clipping_bounds():
    weight, inputs = _fixture()
    bad = signround_train(
        _with_dead_weight(weight, _DEAD),
        inputs,
        bits=4,
        group_size=8,
        iters=200,
        batch_size=8,
        seed=42,
    )
    neutral = signround_train(
        _with_dead_weight(weight, 0.0),
        inputs,
        bits=4,
        group_size=8,
        iters=200,
        batch_size=8,
        seed=42,
    )

    assert bad.scales.max().item() < 0.1
    torch.testing.assert_close(
        bad.scales.float(), neutral.scales.float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        bad.quantized_weight.float(),
        neutral.quantized_weight.float(),
        rtol=0,
        atol=0,
    )
    assert _active_mse(bad.quantized_weight, weight, inputs) == pytest.approx(
        _active_mse(neutral.quantized_weight, weight, inputs), rel=1e-6, abs=1e-10
    )


def test_signround_quantizer_retains_dead_column_from_hessian():
    weight, inputs = _fixture()
    layer = nn.Linear(8, 4, bias=False)
    layer.weight.data.copy_(_with_dead_weight(weight, _DEAD))
    task = SignRound(
        layer,
        SignRoundConfig(
            bits=4,
            group_size=8,
            iters=200,
            batch_size=8,
            seed=42,
            offload=OffloadConfig(enabled=False),
        ),
    )
    task.add_batch(inputs, None)
    result = task.quantize()

    assert result[1].max().item() < 0.1


def test_signround_keeps_live_columns_missing_from_reservoir():
    weight, inputs = _fixture()
    layer = nn.Linear(8, 4, bias=False)
    layer.weight.data.copy_(_with_dead_weight(weight, _DEAD))
    task = SignRound(
        layer,
        SignRoundConfig(bits=4, group_size=8, iters=2, calibration_rows=1, offload=OffloadConfig(enabled=False)),
    )
    inputs[0, 0] = 1.0
    task.add_batch(inputs, None)

    assert task._signround_rows[:, 0].count_nonzero().item() == 0
    decoded, scale, *_ = task.quantize()
    assert scale.min().item() > 1.0
    torch.testing.assert_close(decoded[:, 0], layer.weight[:, 0], rtol=1e-3, atol=0)


def test_tesseraq_build_grid_excludes_dead_columns():
    weight, inputs = _fixture()
    energy = inputs.square().sum(dim=0)
    dead_columns = energy <= 0
    bad = build_grid(
        _with_dead_weight(weight, _DEAD),
        bits=4,
        group_size=8,
        dead_columns=dead_columns,
    )
    live_only = build_grid(weight[:, 1:], bits=4, group_size=7)

    torch.testing.assert_close(bad.scale, live_only.scale, rtol=0, atol=0)
    torch.testing.assert_close(bad.zero, live_only.zero, rtol=0, atol=0)


@pytest.mark.parametrize("quant_out", [False, True])
def test_tesseraq_processor_fits_grid_on_student_inputs(quant_out):
    weight, inputs = _fixture()

    def run(weight_value: float):
        linear = nn.Linear(8, 4, bias=False)
        linear.weight.data.copy_(_with_dead_weight(weight, weight_value))

        class Block(nn.Module):
            def __init__(self, projection):
                super().__init__()
                self.proj = projection

            def forward(self, hidden):
                return self.proj(hidden)

        block = Block(linear)
        processor = TesseraQProcessor(
            tokenizer=None,
            qcfg=TesseraQConfig(
                bits=4,
                group_size=8,
                rounds=1,
                thresholds=(0.8,),
                iterations=2,
                batch_size=1,
                seed=42,
                optimize_scale=False,
                quant_out=quant_out,
            ),
            calibration=None,
        )
        module = NamedModule(block.proj, "proj", "layers.0.proj", 0)
        processor.preprocess(module)
        clean_inputs = [
            [inputs[0].reshape(1, 1, 8)],
            [inputs[1].reshape(1, 1, 8)],
        ]
        layer_inputs = [[batch[0].clone()] for batch in clean_inputs]
        layer_inputs[0][0][..., 0] = 1.0
        with torch.inference_mode():
            targets = [[block(*batch)] for batch in clean_inputs]
        processor.receive_pristine_layer_module(layer_index=0, layer_module=block)
        processor.receive_clean_layer_inputs(layer_index=0, layer_inputs=clean_inputs)
        processor.clean_group_layer_inputs(layer_index=0, layer_inputs=layer_inputs)
        processor.receive_layer_forward_context(
            layer_index=0,
            layer_inputs=layer_inputs,
            layer_input_kwargs=[{}, {}],
            layer_outputs=targets,
        )
        return processor._layer_results[module.full_name]

    bad = run(_DEAD)
    neutral = run(0.0)
    if quant_out:
        assert bad.scales.float().min().item() > 1.0
        assert neutral.scales.float().max().item() < 0.1
        return
    assert bad.scales.float().max().item() < 0.1
    torch.testing.assert_close(
        bad.scales.float(), neutral.scales.float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        bad.dequantized.float(), neutral.dequantized.float(), rtol=0, atol=0
    )
