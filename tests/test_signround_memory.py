# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SignRound transient memory regressions and numerical parity guards."""

import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import SignRoundConfig
from gptqmodel.quantization.quantizer import FitLimits
from gptqmodel.quantization.signround import (
    SignRound,
    _reservoir_update,
    signround_qdq,
    signround_train,
)
from tests.memory_measurement import MIB, measure_peak_memory


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_layer(weight):
    layer = nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device=weight.device
    )
    layer.weight.data.copy_(weight)
    return layer.eval()


def _reference_train(
    weight,
    activations,
    *,
    bits=4,
    group_size=128,
    iters=200,
    batch_size=8,
    learning_rate=0.005,
    seed=42,
    use_best_mse=True,
    scale_dtype=torch.float16,
    replay_dtype=None,
    dead_columns=None,
):
    """Full-plane SignRound reference using the public qdq helper."""
    rows, columns = weight.shape
    if group_size == -1:
        effective_group, groups = columns, 1
    else:
        effective_group = min(group_size, columns)
        groups = (columns + effective_group - 1) // effective_group
    max_abs_value = FitLimits.for_dtype(replay_dtype or weight.dtype).max_abs_value
    work_dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    device = weight.device
    w = weight.detach().to(dtype=work_dtype)
    x = activations.detach().to(device=device, dtype=work_dtype)
    dead = ~x.any(dim=0) if dead_columns is None else dead_columns.to(device=device, dtype=torch.bool)
    if bool(dead.all()):
        dead = torch.zeros_like(dead)
    if bool(dead.any()):
        w = w.clone()
        w.masked_fill_(dead.unsqueeze(0), 0.0)
    v = torch.zeros_like(w, requires_grad=True)
    max_scale = torch.zeros((rows, groups), dtype=work_dtype, device=device, requires_grad=True)
    min_scale = torch.zeros_like(max_scale, requires_grad=True)
    parameters = (v, max_scale, min_scale)
    best = (
        tuple(torch.zeros_like(parameter) for parameter in parameters)
        if use_best_mse
        else tuple(parameter.detach() for parameter in parameters)
    )
    best_score = float("inf")
    best_step = 0
    completed_steps = 0
    generator = torch.Generator(device="cpu").manual_seed(seed)
    sample_count = x.shape[0]

    def decode(values):
        return signround_qdq(
            w,
            *values,
            bits=bits,
            group_size=group_size,
            scale_dtype=scale_dtype,
            max_abs_value=max_abs_value,
        )[0]

    if sample_count > batch_size:
        score_rows = x[torch.randperm(sample_count, generator=generator)[:batch_size].to(device)]
    else:
        score_rows = x
    for step in range(iters):
        if sample_count > batch_size:
            indices = torch.randperm(sample_count, generator=generator)[:batch_size].to(device)
            batch = x[indices]
        else:
            batch = x
        error = decode(parameters) - w
        loss = (batch @ error.T).square().mean()
        with torch.no_grad():
            if step == 0:
                initial_loss = float((x @ error.T).square().mean().item())
            if not torch.isfinite(loss):
                break
            if use_best_mse:
                score = float((score_rows @ error.T).square().mean().item())
                if score < best_score:
                    best_score = score
                    best_step = step
                    for saved, parameter in zip(best, parameters):
                        saved.copy_(parameter)
        loss.backward()
        lr_t = float(learning_rate) * (1.0 - step / float(iters))
        with torch.no_grad():
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.add_(torch.sign(parameter.grad), alpha=-lr_t)
                    parameter.grad = None
            max_scale.clamp_(-1.0, 0.0)
            min_scale.clamp_(-1.0, 0.0)
        completed_steps += 1
    with torch.no_grad():
        selected = None
        if use_best_mse and completed_steps > 0:
            candidate = decode(parameters)
            error = candidate - w
            score = float((score_rows @ error.T).square().mean().item())
            if score < best_score:
                final_loss = score if score_rows is x else float((x @ error.T).square().mean().item())
                if final_loss <= initial_loss:
                    selected = (candidate, parameters)
                    best = tuple(parameter.detach() for parameter in parameters)
                    best_step = completed_steps
                    best_loss = final_loss
        if selected is None:
            if not use_best_mse:
                best_step = completed_steps
            qdq = decode(best)
            best_loss = float((x @ (qdq - w).T).square().mean().item())
            if use_best_mse and (not torch.isfinite(torch.tensor(best_loss)) or best_loss > initial_loss):
                best = tuple(torch.zeros_like(parameter) for parameter in parameters)
                best_step = 0
                qdq = decode(best)
                best_loss = initial_loss
        else:
            qdq = selected[0]
    scale, zero, codes = signround_qdq(
        w,
        best[0],
        best[1],
        best[2],
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
        max_abs_value=max_abs_value,
    )[1:]
    return {
        "quantized_weight": qdq,
        "scales": scale,
        "zeros": zero,
        "v": best[0],
        "max_scale": best[1],
        "min_scale": best[2],
        "codes": codes,
        "best_loss": best_loss,
        "best_step": best_step,
        "steps": completed_steps,
    }


def _run_memory_script(script: str) -> int:
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        __import__("os").pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return int(lines[-1])


def test_signround_linear_capture_does_not_allocate_full_hessian():
    columns = 512
    layer = nn.Linear(columns, 16, bias=False)
    task = SignRound(
        layer,
        SignRoundConfig(bits=4, group_size=64, iters=1, offload=OffloadConfig(enabled=False)),
    )
    inputs = torch.randn(8, columns)
    inputs[:, 3] = 0.0
    task.add_batch(inputs, None)

    owned = []
    if task.H is not None:
        owned.append(task.H)
    owned.extend(task._device_hessian_partials.values())
    assert all(tensor.numel() < columns * columns for tensor in owned)

    diagonal = task._captured_hessian_diagonal(torch.device("cpu"))
    assert diagonal.shape == (columns,)
    assert diagonal[3].item() == 0.0
    assert diagonal[0].item() > 0.0


def test_signround_diagonal_capture_matches_weighted_energy():
    layer = nn.Linear(6, 4, bias=False)
    layer._tp_pad_info = {"pad_cols": 2}
    task = SignRound(
        layer,
        SignRoundConfig(bits=4, group_size=3, iters=1, offload=OffloadConfig(enabled=False)),
    )
    generator = torch.Generator().manual_seed(17)
    inputs = torch.randn(3, 5, 6, generator=generator)
    row_weights = torch.rand(15, generator=generator) + 0.1
    task.add_batch(inputs, None, row_weights=row_weights)

    diagonal = task._captured_hessian_diagonal(torch.device("cpu"))
    expected = torch.zeros(8)
    energy = (inputs.reshape(-1, 6).square() * row_weights.reshape(-1, 1)).sum(dim=0)
    expected[:6] = energy * (2.0 / 15.0)
    torch.testing.assert_close(diagonal, expected, rtol=1e-5, atol=1e-7)


def test_signround_reservoir_keeps_input_precision_and_rechunks():
    torch.manual_seed(3)
    rows = torch.randn(700, 32, dtype=torch.bfloat16)
    weight = torch.randn(4, 32)
    capacity = 300
    config = SignRoundConfig(
        bits=4, group_size=16, iters=1, calibration_rows=capacity, offload=OffloadConfig(enabled=False)
    )
    whole = SignRound(_make_layer(weight), config)
    whole.add_batch(rows, None)
    split = SignRound(_make_layer(weight), config)
    for part in rows.split([7, 250, 1, 300, 142]):
        split.add_batch(part, None)

    assert whole._signround_rows.dtype is torch.bfloat16
    assert split._signround_rows.dtype is torch.bfloat16
    assert torch.equal(whole._signround_rows, split._signround_rows)

    # Independent Algorithm R replay over the source rows.
    generator = random.Random(config.seed)
    expected = rows[:capacity].clone()
    for index in range(capacity, rows.shape[0]):
        slot = generator.randrange(index + 1)
        if slot < capacity:
            expected[slot] = rows[index]
    assert torch.equal(whole._signround_rows, expected)


def test_signround_reservoir_streams_large_batches_in_bounded_chunks():
    torch.manual_seed(5)
    rows = torch.randn(4096, 512, dtype=torch.bfloat16)
    with torch.profiler.profile(profile_memory=True) as profile:
        buffer, seen = _reservoir_update(None, 0, rows, 1024, random.Random(42))
    assert buffer.dtype is torch.bfloat16
    assert seen == 4096
    largest = max(
        event.cpu_memory_usage for event in profile.events() if event.cpu_memory_usage > 0
    )
    # A full FP32 conversion of this batch is 8 MiB; bounded chunks stay under 2 MiB.
    assert largest < 2 * 1024 * 1024


def test_signround_reservoir_streams_noncontiguous_rows_in_order():
    torch.manual_seed(11)
    rows = torch.randn(64, 12, 24, dtype=torch.float16).transpose(0, 1)
    assert not rows.is_contiguous()
    capacity = 64
    buffer, seen = _reservoir_update(None, 0, rows, capacity, random.Random(42))

    flat = rows.contiguous().reshape(-1, 24)
    generator = random.Random(42)
    expected = flat[:capacity].clone()
    for index in range(capacity, flat.shape[0]):
        slot = generator.randrange(index + 1)
        if slot < capacity:
            expected[slot] = flat[index]

    assert buffer.dtype is torch.float16
    assert seen == flat.shape[0]
    assert torch.equal(buffer, expected)


def test_signround_solve_keeps_source_precision_and_cpu_reservoir(monkeypatch):
    import gptqmodel.quantization.signround as signround_module

    torch.manual_seed(9)
    weight = torch.randn(8, 16, dtype=torch.bfloat16)
    layer = _make_layer(weight)
    task = SignRound(
        layer,
        SignRoundConfig(
            bits=4,
            group_size=8,
            iters=2,
            batch_size=4,
            calibration_rows=8,
            offload=OffloadConfig(enabled=False),
        ),
    )
    inputs = torch.randn(12, 16, dtype=torch.bfloat16)
    task.add_batch(inputs, None)

    captured = {}
    original = signround_module.signround_train

    def spy(weight_arg, activations, **kwargs):
        captured["weight_dtype"] = weight_arg.dtype
        captured["activation_dtype"] = activations.dtype
        captured["activation_device"] = activations.device.type
        return original(weight_arg, activations, **kwargs)

    monkeypatch.setattr(signround_module, "signround_train", spy)
    replay, *_ = task.quantize()
    assert captured["weight_dtype"] is torch.bfloat16
    assert captured["activation_dtype"] is torch.bfloat16
    assert captured["activation_device"] == "cpu"
    assert torch.isfinite(replay).all()


@pytest.mark.parametrize(
    ("bits", "group_size", "use_best_mse", "dtype", "dead_column"),
    [
        (4, 5, True, torch.float32, False),
        (2, 1, False, torch.float32, False),
        (8, -1, True, torch.float32, False),
        (4, 5, True, torch.float16, False),
        (4, 5, True, torch.float64, False),
        (4, 5, True, torch.float32, True),
    ],
)
def test_signround_train_matches_full_plane_reference(
    bits, group_size, use_best_mse, dtype, dead_column
):
    generator = torch.Generator().manual_seed(41)
    weight = torch.randn(12, 24, generator=generator).to(dtype)
    activations = torch.randn(37, 24, generator=generator)
    dead_columns = None
    if dead_column:
        weight[:, 3] = 0.0
        activations[:, 3] = 0.0
        dead_columns = activations.abs().sum(dim=0) == 0
    kwargs = {
        "bits": bits,
        "group_size": group_size,
        "iters": 3,
        "batch_size": 4,
        "learning_rate": 0.005,
        "seed": 7,
        "use_best_mse": use_best_mse,
        "dead_columns": dead_columns,
    }
    actual = signround_train(weight, activations, **kwargs)
    expected = _reference_train(weight, activations, **kwargs)
    for name in ("quantized_weight", "scales", "zeros", "v", "max_scale", "min_scale", "codes"):
        observed = getattr(actual, name)
        reference = expected[name]
        assert observed.dtype is reference.dtype
        assert torch.equal(observed, reference), name
    assert actual.best_step == expected["best_step"]
    assert actual.steps == expected["steps"]
    assert actual.best_loss == pytest.approx(expected["best_loss"], rel=1e-7, abs=1e-12)


def test_signround_train_noncontiguous_activation_matches_fp64_oracle():
    generator = torch.Generator().manual_seed(13)
    weight = torch.randn(8, 24, generator=generator)
    activations = torch.randn(24, 20, generator=generator).T
    assert not activations.is_contiguous()
    result = signround_train(
        weight, activations, bits=4, group_size=5, iters=4, batch_size=4, seed=3
    )
    oracle = (
        activations.double() @ (result.quantized_weight.double() - weight.double()).T
    ).square().mean().item()
    assert result.best_loss == pytest.approx(oracle, rel=1e-6, abs=1e-9)
    assert torch.isfinite(result.quantized_weight).all()


def test_signround_train_boundary_and_empty_cases():
    weight = torch.randn(4, 8)
    with pytest.raises(ValueError, match="at least one calibration row"):
        signround_train(weight, torch.empty(0, 8))
    with pytest.raises(ValueError, match="do not match activation width"):
        signround_train(weight, torch.randn(3, 7))
    with pytest.raises(ValueError, match="dead_columns shape"):
        signround_train(weight, torch.randn(3, 8), dead_columns=torch.zeros(7, dtype=torch.bool))
    with pytest.raises(ValueError, match="initial calibration loss is non-finite"):
        signround_train(torch.empty(0, 8), torch.randn(3, 8))
    bad = torch.randn(4, 8)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite weights and calibration rows"):
        signround_train(bad, torch.randn(3, 8))
    with pytest.raises(ValueError, match="finite weights and calibration rows"):
        signround_train(weight, torch.full((3, 8), float("inf")))

    # All-zero weights and all-zero calibration columns remain finite.
    zero_result = signround_train(
        torch.zeros(4, 8),
        torch.zeros(5, 8),
        bits=4,
        group_size=8,
        iters=2,
        batch_size=2,
        seed=1,
    )
    assert torch.isfinite(zero_result.quantized_weight).all()
    assert torch.isfinite(zero_result.scales).all()


def test_signround_train_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
def hwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
import gptqmodel.quantization.signround as sr
torch.set_num_threads(4)
torch.manual_seed(0)
weight = torch.randn(4096, 4096, dtype=torch.float16)
activations = torch.randn(128, 4096)
gc.collect()
baseline = hwm()
result = sr.signround_train(
    weight, activations, bits=4, group_size=128, iters=2, batch_size=8, seed=42
)
assert torch.isfinite(result.quantized_weight).all()
print(hwm() - baseline)
"""
    peak_kb = _run_memory_script(script)
    # Full-plane base commit peaks near 600 MiB; bounded chunks stay under 450 MiB.
    assert peak_kb < 450 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_signround_train_peak_memory_bounded_cuda():
    torch.manual_seed(0)
    # Three row chunks keep the full-plane regression visible even with a large workspace.
    weight = torch.randn(4096, 2048, dtype=torch.float16, device="cuda")
    activations = torch.randn(128, 2048, dtype=torch.float32, device="cuda")

    def run():
        return signround_train(
            weight, activations, bits=4, group_size=128, iters=2, batch_size=8, seed=42
        )

    def validate(result):
        assert torch.isfinite(result.quantized_weight).all()

    report = measure_peak_memory(
        run,
        validate=validate,
        baseline_matmul_shapes=[((128, 2048), (2048, 1366), torch.float32)],
        device="cuda",
    )
    # After workspace and outputs, chunked training used at most 101 MiB
    # across backends, while full-plane training needed at least 131 MiB.
    report.assert_within(116 * MIB, label="SignRound train")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_signround_cuda_solver_streams_cpu_reservoir():
    generator = torch.Generator().manual_seed(21)
    weight = torch.randn(64, 128, generator=generator, dtype=torch.float16)
    activations = torch.randn(48, 128, generator=generator, dtype=torch.bfloat16)
    kwargs = {"bits": 4, "group_size": 32, "iters": 3, "batch_size": 8, "seed": 5}
    reference = signround_train(weight, activations, **kwargs)
    actual = signround_train(weight.cuda(), activations, **kwargs)
    assert torch.equal(actual.codes.cpu(), reference.codes)
    assert torch.equal(actual.quantized_weight.cpu(), reference.quantized_weight)
    assert actual.best_step == reference.best_step
