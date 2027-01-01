# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DuQuant processor, capture, replay and effective-weight scratch ceilings."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.duquant_processor import DuQuantProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.quantization.config import CalibrationConfig, DuQuantConfig
from gptqmodel.quantization.duquant import (
    DuQuant,
    DuQuantResult,
    _inverse_weight_inplace,
    duquant_effective_weight,
    fit_duquant,
)
from gptqmodel.quantization.duquant_codec import LAYOUT_VERSION, decode_weight


MIB = 1024 * 1024
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure_peak(device, fn, ignore=()):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    probe = _LiveBytesProbe(ignore)
    with probe:
        fn()
    return probe.peak


def _manual_result(device, *, rows=4096, columns=4096, block_size=128):
    generator = torch.Generator(device="cpu").manual_seed(61)
    codes = torch.randint(0, 256, (rows, (columns + 1) // 2), generator=generator, dtype=torch.uint8)
    delta = (torch.rand(rows, generator=generator) * 0.1 + 0.01).to(torch.float16)
    zero = torch.randint(-8, 8, (rows,), generator=generator, dtype=torch.int16)
    return DuQuantResult(
        codes=codes.to(device),
        delta=delta.to(device),
        zero=zero.to(device),
        smooth_scale=torch.ones(columns, dtype=torch.float16, device=device),
        perm=torch.arange(columns, dtype=torch.int32, device=device),
        rotations=torch.empty((0, 1, block_size, block_size), dtype=torch.float16, device=device),
        in_features=columns,
        out_features=rows,
        bits=4,
        activation_bits=4,
        block_size=block_size,
        shared_rotation=False,
        layout_version=LAYOUT_VERSION,
        alpha=0.6,
        clip_ratio_weight=0.8,
        clip_ratio_activation=0.9,
        max_rotation_steps=0,
        permutation_rounds=0,
        rotation_seed=0,
        smoothing=False,
        stats={},
    )


@pytest.mark.parametrize("device", DEVICES)
def test_processor_weight_diff_is_staged_in_chunks(monkeypatch, device):
    rows, columns = 4096, 4096
    linear = torch.nn.Linear(columns, rows, bias=True, dtype=torch.bfloat16, device=device)
    named = NamedModule(HookedLinear.from_linear(linear), "proj", "proj", 0)
    qcfg = DuQuantConfig(
        block_size=128,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
    )
    processor = DuQuantProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    monkeypatch.setattr(processor, "draw_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(processor, "record_stat_row", lambda *args, **kwargs: None)
    processor.preprocess(named)
    task = processor.tasks["proj"]
    monkeypatch.setattr(task, "free", lambda: None)
    task.nsamples = 4
    result = _manual_result(device, rows=rows, columns=columns)
    monkeypatch.setattr(task, "quantize", lambda: (result, 0.0, 0.0))

    expected_effective = _inverse_weight_inplace(
        decode_weight(result.codes, result.delta, result.zero, in_features=columns),
        result.rotations.to(device=device, dtype=torch.float32),
        None,
        result.smooth_scale.to(device=device, dtype=torch.float32),
        result.block_size,
        False,
    )
    original_weight = named.weight.detach().to(device="cpu", dtype=torch.float32)
    expected_diff = original_weight - expected_effective.to(device="cpu", dtype=torch.float32)
    expected_wq = expected_effective.to(device="cpu", dtype=named.weight.dtype)

    peak = _measure_peak(device, lambda: processor.process(named), ignore=(named.weight,))
    assert peak < 192 * MIB, f"{device} processor weight diff peak {peak / MIB:.2f} MiB"

    diff = named.state["w_wq_diff"]
    wq = named.state["wq"]
    assert diff.shape == (rows, columns) and diff.dtype == torch.float32
    assert wq.shape == (rows, columns) and wq.dtype == named.weight.dtype
    assert torch.equal(diff, expected_diff)
    assert torch.equal(wq, expected_wq)

    replay = named.module._dq_replay
    assert replay.dq_codes.device == named.weight.device
    assert torch.equal(replay.dq_codes, result.codes.to(device=replay.dq_codes.device))
    processor.prepare_layer_post_quantize(
        model=None,
        layer_module=named.module,
        layer_index=0,
        processed_modules={"proj": named},
        is_lm_head_module=False,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_effective_weight_chunks_fill_destination(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    result = _manual_result(device)
    from gptqmodel.nn_modules.qlinear.duquant import DuQuantLinear

    module = DuQuantLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=False,
        block_size=result.block_size,
        shared_rotation=result.shared_rotation,
        activation_bits=result.activation_bits,
        clip_ratio_activation=result.clip_ratio_activation,
        layout_version=result.layout_version,
        dtype=torch.float16,
    )
    module.pack(duquant_result=result)
    module = module.to(device)
    resident = tuple(
        tensor for tensor in module.buffers() if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
    )
    peak = _measure_peak(
        device,
        lambda: module.effective_weight(torch.float16),
        ignore=resident,
    )
    assert peak < 80 * MIB, f"{device} module effective_weight peak {peak / MIB:.2f} MiB"

    expected = module.dequantize_weight(torch.float32).to(torch.float16)
    actual = module.effective_weight(torch.float16)
    assert torch.equal(actual, expected)
    assert actual.shape == (result.out_features, result.in_features)


@pytest.mark.parametrize("device", DEVICES)
def test_free_effective_weight_chunks_fill_destination(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    result = _manual_result(device)
    resident = (result.codes, result.delta, result.zero, result.smooth_scale, result.perm, result.rotations)
    peak = _measure_peak(
        device,
        lambda: duquant_effective_weight(result, torch.float16),
        ignore=resident,
    )
    assert peak < 80 * MIB, f"{device} duquant_effective_weight peak {peak / MIB:.2f} MiB"
    actual = duquant_effective_weight(result, torch.float16)
    expected = decode_weight(result.codes, result.delta, result.zero, in_features=result.in_features).to(
        torch.float16
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_stages_cpu_calibration_rows_without_full_copy(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    rows, columns = 2048, 4096
    torch.manual_seed(67)
    linear = torch.nn.Linear(columns, columns, bias=False, dtype=torch.float32, device=device)
    qcfg = DuQuantConfig(
        block_size=128,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
    )
    task = DuQuant(linear, qcfg)
    calibration = torch.randn(rows, columns, dtype=torch.float32)
    task._rows = calibration
    task.nsamples = rows
    task.total_rows_seen = rows
    captured = {}

    def run():
        result, _, _ = task.quantize()
        captured["result"] = result
        return result

    peak = _measure_peak(device, run, ignore=(linear.weight, calibration))
    assert peak < 108 * MIB, f"{device} quantize peak {peak / MIB:.2f} MiB"

    gpu_rows = calibration.to(device=device)
    expected = fit_duquant(
        linear.weight,
        gpu_rows,
        bits=4,
        activation_bits=4,
        block_size=128,
        shared_rotation=False,
        max_rotation_steps=0,
        permutation_rounds=0,
        alpha=0.6,
        clip_ratio_weight=0.8,
        clip_ratio_activation=0.9,
        rotation_seed=0,
        smoothing=False,
        layout_version=LAYOUT_VERSION,
    )
    actual = captured["result"]
    for name in ("codes", "delta", "zero", "smooth_scale", "perm", "rotations"):
        assert torch.equal(getattr(actual, name), getattr(expected, name)), name


@pytest.mark.parametrize("device", DEVICES)
def test_add_batch_finite_check_and_sample_copy_are_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    torch.manual_seed(71)
    linear = torch.nn.Linear(4096, 8, bias=False, dtype=torch.bfloat16, device=device)
    qcfg = DuQuantConfig(
        block_size=128,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
    )
    task = DuQuant(linear, qcfg)
    x = torch.randn(8192, 4096, dtype=torch.bfloat16, device=device)
    peak = _measure_peak(device, lambda: task.add_batch(x), ignore=(x,))
    assert peak < 80 * MIB, f"{device} add_batch peak {peak / MIB:.2f} MiB"
    assert task.nsamples == 2048
    expected = x[::4].to(device="cpu", dtype=torch.float32)
    assert torch.equal(task._rows, expected)

    bad = x.clone()
    bad[-1, -1] = float("nan")
    task.free()
    with pytest.raises(ValueError, match="non-finite"):
        task.add_batch(bad)


@pytest.mark.parametrize("device", DEVICES)
def test_fit_cpu_activation_finite_check_rejects_tail_chunk(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    torch.manual_seed(73)
    weight = torch.randn(8, 4096, dtype=torch.float32, device=device)
    activations = torch.randn(2048, 4096, dtype=torch.float32)
    activations[-1, 0] = float("nan")
    with pytest.raises(ValueError, match="activations must contain only finite values"):
        fit_duquant(
            weight,
            activations,
            block_size=128,
            max_rotation_steps=0,
            permutation_rounds=0,
            smoothing=False,
        )
