# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""OmniQuant bounded-scratch, copy-reuse and numerical parity regressions."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.looper.omniquant_processor as processor_module
import gptqmodel.quantization.omniquant as omniquant
from gptqmodel.looper.input_cache import CapturedAttnMasks
from gptqmodel.looper.omniquant_processor import OmniQuantProcessor, _clone_to
from gptqmodel.quantization.omniquant import (
    OmniQuantBlockTrainer,
    _clone_block,
    _OmniLinear,
    fake_quant_weight,
    fold_let_scales,
    fold_linear_parameters,
)
from gptqmodel.quantization.quantizer import finite_grid_steps
from tests.memory_measurement import measure_peak_memory


REPO_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
_MIN_SCALE = 1e-5
_MAX_SCALE = 1e4


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by one measured call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = set()
        for tensor in ignore:
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
                storage = tensor.untyped_storage()
                self._ignore.add((tensor.device.type, tensor.device.index, storage.data_ptr()))

    def _clean(self):
        for key in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[key]

    def _track(self, result):
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            key = (tensor.device.type, tensor.device.index, storage.data_ptr())
            if key in self._refs or key in self._ignore:
                continue
            self._refs[key] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = fn()
    return probe.peak, result


def _cuda_peak_bytes(fn, device):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    torch.cuda.empty_cache()
    return peak


def _run_peak_script(script: str) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return int(lines[-1])


def _full_plane_reference(
    weight,
    *,
    bits,
    group_size,
    low_factor,
    up_factor,
    learn,
    replay_dtype,
):
    """Independent full-plane formulation of the OmniQuant affine grid."""

    work_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    work = weight.to(dtype=work_dtype)
    out_features, in_features = work.shape
    beta = low_factor.to(device=work.device, dtype=work_dtype)
    gamma = up_factor.to(device=work.device, dtype=work_dtype)
    if group_size == -1 or group_size >= in_features:
        raw_min = work.amin(dim=1, keepdim=True)
        raw_max = work.amax(dim=1, keepdim=True)
    else:
        full = in_features // group_size
        remainder = in_features % group_size
        mins = []
        maxs = []
        if full:
            chunk = work[:, : full * group_size].reshape(out_features, full, group_size)
            mins.append(chunk.amin(dim=2))
            maxs.append(chunk.amax(dim=2))
        if remainder:
            tail = work[:, full * group_size :]
            mins.append(tail.amin(dim=1, keepdim=True))
            maxs.append(tail.amax(dim=1, keepdim=True))
        raw_min = torch.cat(mins, dim=1)
        raw_max = torch.cat(maxs, dim=1)
    low = torch.minimum(beta * raw_min, torch.zeros_like(raw_min))
    high = torch.maximum(gamma * raw_max, torch.zeros_like(raw_max))
    maxq = float((1 << bits) - 1)
    scale = torch.clamp((high - low) / maxq, min=_MIN_SCALE, max=_MAX_SCALE)
    zero = torch.round(torch.clamp(-low / scale, min=-_MAX_SCALE, max=_MAX_SCALE))
    zero = torch.clamp(zero, min=0.0, max=maxq)

    def repeat_groups(values):
        if group_size == -1 or group_size >= in_features:
            return values.repeat_interleave(in_features, dim=1)
        return values.repeat_interleave(group_size, dim=1)[:, :in_features]

    scale_col = repeat_groups(scale)
    zero_col = repeat_groups(zero)
    scaled = work / scale_col
    rounded = torch.round(scaled)
    if learn:
        rounded = scaled + (rounded - scaled).detach()
    if replay_dtype == torch.float16:
        with torch.no_grad():
            stored_scale = scale.to(torch.float16).to(scale.dtype)
            limit = finite_grid_steps(
                torch.maximum(scale, stored_scale),
                torch.finfo(torch.float16).max,
            )
            limit = repeat_groups(limit)
        rounded = torch.clamp(rounded, min=-limit, max=limit)
    codes = torch.clamp(rounded + zero_col, min=0.0, max=maxq)
    quantized = scale_col * (codes - zero_col)
    return quantized, scale, zero, beta, gamma


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("learn", [False, True])
@pytest.mark.parametrize("replay_dtype", [None, torch.float16])
def test_tiled_fake_quant_matches_full_plane_reference(monkeypatch, device, dtype, learn, replay_dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(19)
    out_features, in_features, group_size = 11, 17, 4
    groups = (in_features + group_size - 1) // group_size
    weight = torch.randn(out_features, in_features, dtype=dtype, device=device)
    weight[0] = weight[0].abs() + 0.1
    weight[1] = -(weight[1].abs() + 0.1)
    low = torch.rand(out_features, groups, dtype=dtype, device=device)
    up = torch.rand(out_features, groups, dtype=dtype, device=device)
    reference = _full_plane_reference(
        weight,
        bits=4,
        group_size=group_size,
        low_factor=low,
        up_factor=up,
        learn=learn,
        replay_dtype=replay_dtype,
    )

    monkeypatch.setattr(omniquant, "_FAKE_QUANT_TILE_ELEMENTS", 20, raising=False)
    actual = fake_quant_weight(
        weight,
        bits=4,
        group_size=group_size,
        low_factor=low,
        up_factor=up,
        learn=learn,
        replay_dtype=replay_dtype,
    )
    assert torch.equal(actual.quantized, reference[0])
    assert torch.equal(actual.scales, reference[1])
    assert torch.equal(actual.zeros, reference[2])
    assert torch.equal(actual.low_factor, reference[3])
    assert torch.equal(actual.up_factor, reference[4])
    # 17 columns at 20 elements per tile force a one-row tile boundary.
    assert out_features > max(1, 20 // in_features)


def test_tiled_fake_quant_gradients_match_full_plane_reference(monkeypatch):
    torch.manual_seed(23)
    out_features, in_features, group_size = 11, 17, 4
    groups = (in_features + group_size - 1) // group_size
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        for dtype in (torch.float32, torch.float64):
            weight = torch.randn(out_features, in_features, dtype=dtype, device=device)
            low = torch.rand(out_features, groups, dtype=dtype, device=device)
            up = torch.rand(out_features, groups, dtype=dtype, device=device)
            grads = [
                torch.randn(out_features, in_features, dtype=dtype, device=device),
                torch.randn(out_features, groups, dtype=dtype, device=device),
                torch.randn(out_features, groups, dtype=dtype, device=device),
            ]
            w_ref = weight.detach().clone().requires_grad_(True)
            lo_ref = low.detach().clone().requires_grad_(True)
            up_ref = up.detach().clone().requires_grad_(True)
            ref = _full_plane_reference(
                w_ref,
                bits=4,
                group_size=group_size,
                low_factor=lo_ref,
                up_factor=up_ref,
                learn=True,
                replay_dtype=torch.float16,
            )
            ref_loss = (ref[0] * grads[0]).sum() + (ref[1] * grads[1]).sum() + (ref[2] * grads[2]).sum()
            ref_loss.backward()
            expected = [w_ref.grad.clone(), lo_ref.grad.clone(), up_ref.grad.clone()]

            monkeypatch.setattr(omniquant, "_FAKE_QUANT_TILE_ELEMENTS", 20, raising=False)
            w = weight.detach().clone().requires_grad_(True)
            lo = low.detach().clone().requires_grad_(True)
            up_grad = up.detach().clone().requires_grad_(True)
            actual = fake_quant_weight(
                w,
                bits=4,
                group_size=group_size,
                low_factor=lo,
                up_factor=up_grad,
                learn=True,
                replay_dtype=torch.float16,
            )
            loss = (
                (actual.quantized * grads[0]).sum()
                + (actual.scales * grads[1]).sum()
                + (actual.zeros * grads[2]).sum()
            )
            loss.backward()
            tolerance = 0.0 if dtype == torch.float32 else 1e-12
            for left, right in zip((w.grad, lo.grad, up_grad.grad), expected):
                if tolerance == 0.0:
                    assert torch.equal(left, right)
                else:
                    torch.testing.assert_close(left, right, rtol=0, atol=tolerance)


@pytest.mark.parametrize("path", ["reference", "production"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("in_features", "group_size"), [(17, 4), (16, 4), (17, -1)])
def test_fake_quant_gradients_repeat_bitwise(path, device, dtype, in_features, group_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(23)
    out_features = 11
    groups = 1 if group_size == -1 else (in_features + group_size - 1) // group_size
    weight = torch.randn(out_features, in_features, dtype=dtype, device=device)
    low = torch.rand(out_features, groups, dtype=dtype, device=device)
    up = torch.rand_like(low)
    upstream = (torch.randn_like(weight), torch.randn_like(low), torch.randn_like(up))
    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int64
    first = None
    for _ in range(8):
        w, lo, hi = (tensor.detach().requires_grad_() for tensor in (weight, low, up))
        kwargs = {
            "bits": 4,
            "group_size": group_size,
            "low_factor": lo,
            "up_factor": hi,
            "learn": True,
            "replay_dtype": torch.float16,
        }
        if path == "reference":
            quantized, scales, zeros, _, _ = _full_plane_reference(w, **kwargs)
        else:
            result = fake_quant_weight(w, **kwargs)
            quantized, scales, zeros = result.quantized, result.scales, result.zeros
        values = (quantized, scales, zeros)
        gradients = torch.autograd.grad(values, (w, lo, hi), grad_outputs=upstream)
        observed = tuple(tensor.detach().view(bit_dtype) for tensor in (*gradients, *values))
        if first is None:
            first = observed
        else:
            for actual, expected in zip(observed, first):
                assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_fp16_replay_clamps_only_out_of_range_codes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    weight = torch.tensor([[0.0, 65504.0, 0.0, 15.0, -80000.0]], dtype=torch.float32, device=device)
    unrestricted = fake_quant_weight(weight, bits=4, group_size=2)
    bounded = fake_quant_weight(weight, bits=4, group_size=2, replay_dtype=torch.float16)
    assert torch.equal(bounded.scales, unrestricted.scales)
    assert torch.equal(bounded.zeros, unrestricted.zeros)

    expected = weight.clone()
    expected[0, 1] = 14 * weight.new_tensor(65504.0 / 15)
    expected[0, -1] = -12 * weight.new_tensor(80000.0 / 15)
    torch.testing.assert_close(bounded.quantized, expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(unrestricted.quantized, weight, rtol=1e-6, atol=0)
    assert torch.equal(bounded.quantized[:, 2:4], unrestricted.quantized[:, 2:4])

    stored_scales = bounded.scales.half()
    assert torch.isinf(weight.new_tensor([15, 13]).half() * stored_scales[:, [0, 2]]).all()
    assert torch.isfinite(weight.new_tensor([14, 12]).half() * stored_scales[:, [0, 2]]).all()


class _ToyBlock(nn.Module):
    def __init__(self, hidden=8, mlp=12, kv_heads=2, heads=2):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(hidden, heads * 4, bias=True)
        self.self_attn.k = nn.Linear(hidden, kv_heads * 4, bias=True)
        self.self_attn.v = nn.Linear(hidden, kv_heads * 4, bias=True)
        self.self_attn.out = nn.Linear(kv_heads * 4, hidden, bias=False)
        self.post_attn_layernorm = nn.LayerNorm(hidden)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, mlp, bias=False)
        self.mlp.up = nn.Linear(hidden, mlp, bias=False)
        self.mlp.down = nn.Linear(mlp, hidden, bias=False)

    def forward(self, x):
        normed = self.input_layernorm(x)
        value = self.self_attn.v(normed)
        hidden = x + self.self_attn.out(value)
        normed2 = self.post_attn_layernorm(hidden)
        gate = self.mlp.gate(normed2)
        up = self.mlp.up(normed2)
        return hidden + self.mlp.down(torch.nn.functional.silu(gate) * up)


def test_trainer_chunking_preserves_trained_parameters(monkeypatch):
    torch.manual_seed(5)
    block = _ToyBlock()
    targets = {
        path: {"bits": 4, "group_size": 8}
        for path in (
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.out",
            "mlp.gate",
            "mlp.up",
            "mlp.down",
        )
    }
    norm_groups = {
        "input_layernorm": ("self_attn.q", "self_attn.k", "self_attn.v"),
        "post_attn_layernorm": ("mlp.gate", "mlp.up"),
    }
    activation_peaks = {
        "self_attn.q": torch.ones(8),
        "mlp.up": torch.ones(8),
        "self_attn.out": torch.ones(8),
    }
    weight_peaks = {path: block.get_submodule(path).weight.abs().amax(dim=0) for path in activation_peaks}
    inputs = [[torch.randn(1, 3, 8)], [torch.randn(1, 3, 8)]]
    outputs = [[block(item[0])] for item in inputs]

    def run(tile_elements):
        monkeypatch.setattr(omniquant, "_FAKE_QUANT_TILE_ELEMENTS", tile_elements, raising=False)
        trainer = OmniQuantBlockTrainer(
            block,
            targets=targets,
            norm_groups=norm_groups,
            v_out=("self_attn.v", "self_attn.out"),
            lwc=True,
            let=True,
            alpha=0.5,
            group_size=8,
            activation_peaks=activation_peaks,
            weight_peaks=weight_peaks,
        )
        loss = trainer.train(
            inputs=inputs,
            outputs=outputs,
            epochs=2,
            lwc_lr=1e-2,
            let_lr=1e-2,
            weight_decay=0.0,
        )
        return trainer, loss

    full, full_loss = run(10**9)
    tiled, tiled_loss = run(16)
    assert full_loss == tiled_loss
    assert full.let_scales.keys() == tiled.let_scales.keys()
    for path in full.let_scales:
        assert torch.equal(full.let_scales[path], tiled.let_scales[path])
    for path in full.lwc_factors:
        for left, right in zip(full.lwc_factors[path], tiled.lwc_factors[path]):
            assert torch.equal(left, right)


@pytest.mark.parametrize("mode", ["input", "both"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_let_fold_matches_full_plane_oracle(device, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(53)
    out_features, in_features, group_size = 11, 17, 4
    groups = (in_features + group_size - 1) // group_size
    lin = nn.Linear(in_features, out_features, bias=True).to(device)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(out_features, in_features))
        lin.bias.copy_(torch.randn(out_features))
    in_scale = (torch.rand(in_features, device=device) + 0.2).requires_grad_(True)
    out_scale = (
        (torch.rand(out_features, device=device) + 0.2).requires_grad_(True)
        if mode == "both"
        else None
    )
    low = torch.rand(out_features, groups, device=device, requires_grad=True)
    up = torch.rand(out_features, groups, device=device, requires_grad=True)
    x = torch.randn(3, in_features, device=device, requires_grad=True)

    # Independent full-plane reference: manual fold plus the full-plane
    # affine-grid formulation, with no shared tiling or fold helper.
    ref_in = in_scale.detach().clone().requires_grad_(True)
    ref_out = (
        out_scale.detach().clone().requires_grad_(True)
        if out_scale is not None
        else None
    )
    ref_low = low.detach().clone().requires_grad_(True)
    ref_up = up.detach().clone().requires_grad_(True)
    ref_x = x.detach().clone().requires_grad_(True)
    base = lin.weight.detach().float()
    folded = base
    bias = lin.bias.detach().float()
    if ref_out is not None:
        folded = folded / ref_out[:, None]
        bias = bias / ref_out
    folded = folded * ref_in[None, :]
    ref_quantized, _, _, _, _ = _full_plane_reference(
        folded,
        bits=4,
        group_size=group_size,
        low_factor=torch.sigmoid(ref_low),
        up_factor=torch.sigmoid(ref_up),
        learn=True,
        replay_dtype=torch.float16,
    )
    expected = torch.nn.functional.linear(ref_x, ref_quantized, bias)
    upstream = torch.randn_like(expected)
    (expected * upstream).sum().backward()

    module = _OmniLinear(
        lin,
        bits=4,
        group_size=group_size,
        replay_dtype=torch.float16,
        input_scale_ref=in_scale,
        output_scale_ref=out_scale,
        low_raw_ref=low,
        up_raw_ref=up,
    ).to(device)
    actual = module(x)
    (actual * upstream).sum().backward()

    assert torch.equal(actual, expected)
    assert torch.equal(x.grad, ref_x.grad)
    assert torch.equal(in_scale.grad, ref_in.grad)
    assert torch.equal(low.grad, ref_low.grad)
    assert torch.equal(up.grad, ref_up.grad)
    if out_scale is not None:
        assert torch.equal(out_scale.grad, ref_out.grad)


@pytest.mark.parametrize("mode", ["none", "input", "both"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_let_fold_saves_no_cloned_full_plane(device, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(59)
    out_features, in_features, group_size = 128, 256, 32
    groups = (in_features + group_size - 1) // group_size
    lin = nn.Linear(in_features, out_features, bias=False).to(device)
    in_scale = (
        (torch.rand(in_features, device=device) + 0.2).requires_grad_(True)
        if mode != "none"
        else None
    )
    out_scale = (
        (torch.rand(out_features, device=device) + 0.2).requires_grad_(True)
        if mode == "both"
        else None
    )
    low = torch.rand(out_features, groups, device=device, requires_grad=True)
    up = torch.rand(out_features, groups, device=device, requires_grad=True)
    module = _OmniLinear(
        lin,
        bits=4,
        group_size=group_size,
        replay_dtype=torch.float16,
        input_scale_ref=in_scale,
        output_scale_ref=out_scale,
        low_raw_ref=low,
        up_raw_ref=up,
    ).to(device)
    x = torch.randn(2, in_features, device=device, requires_grad=True)
    saved = {}

    def pack(tensor):
        saved[tensor.untyped_storage().data_ptr()] = (
            tensor.numel() * tensor.element_size()
        )
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        module(x)

    weight_bytes = module.weight.numel() * module.weight.element_size()
    base_ptr = module.weight.untyped_storage().data_ptr()
    new_full_planes = [
        ptr
        for ptr, size in saved.items()
        if ptr != base_ptr and size >= weight_bytes
    ]
    # The quantized weight is required; LET folds may save one plane for the
    # input scale and one for the output scale, but never the old pre-fold
    # weight clone.
    allowed = {"none": 1, "input": 2, "both": 3}[mode]
    assert len(new_full_planes) <= allowed


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_no_let_linear_quantizes_owned_weight(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(61)
    lin = nn.Linear(32, 16, bias=True).to(device)
    module = _OmniLinear(
        lin,
        bits=4,
        group_size=8,
        replay_dtype=torch.float16,
    ).to(device)
    captured = {}
    original = omniquant.fake_quant_weight

    def capture(weight, **kwargs):
        captured["ptr"] = weight.data_ptr()
        return original(weight, **kwargs)

    monkeypatch.setattr(omniquant, "fake_quant_weight", capture)
    x = torch.randn(2, 32, device=device)
    module(x)
    assert captured["ptr"] == module.weight.data_ptr()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("with_output_scale", [False, True])
def test_fold_linear_parameters_in_place_matches_reference(dtype, with_output_scale):
    torch.manual_seed(31)
    weight = torch.randn(8, 12, dtype=dtype, requires_grad=True)
    bias = torch.randn(8, dtype=dtype, requires_grad=True)
    input_scale = (torch.rand(12) + 0.5).detach().requires_grad_(True)
    output_scale = (torch.rand(8) + 0.5).detach().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    i_ref = input_scale.detach().clone().requires_grad_(True)
    o_ref = output_scale.detach().clone().requires_grad_(True)
    expected_w = w_ref.float()
    expected_b = b_ref.float()
    if with_output_scale:
        expected_w = expected_w / o_ref[:, None]
        expected_b = expected_b / o_ref
    expected_w = expected_w * i_ref[None, :]
    upstream = torch.randn(8, 12)
    ((expected_w * upstream).sum() + expected_b.sum()).backward()
    expected_grads = [
        w_ref.grad.clone(),
        b_ref.grad.clone(),
        i_ref.grad.clone(),
        o_ref.grad.clone() if with_output_scale else None,
    ]

    actual_w, actual_b = fold_linear_parameters(
        weight,
        bias,
        input_scale=input_scale,
        output_scale=output_scale if with_output_scale else None,
    )
    ((actual_w * upstream).sum() + actual_b.sum()).backward()
    assert torch.equal(actual_w, expected_w)
    assert torch.equal(actual_b, expected_b)
    for left, right in zip(
        (
            weight.grad,
            bias.grad,
            input_scale.grad,
            output_scale.grad if with_output_scale else None,
        ),
        expected_grads,
    ):
        if right is None:
            assert left is None
        else:
            assert torch.equal(left, right)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fold_let_scales_matches_out_of_place_reference(dtype):
    torch.manual_seed(37)
    block = _ToyBlock().to(dtype=dtype)
    scales = {
        "input_layernorm": torch.rand(8) + 0.2,
        "post_attn_layernorm": torch.rand(8) + 0.2,
        "self_attn.v": torch.rand(8) + 0.2,
    }
    before = {name: tensor.detach().clone() for name, tensor in block.named_parameters()}
    fold_let_scales(
        block,
        norm_groups={
            "input_layernorm": ("self_attn.q", "self_attn.k", "self_attn.v"),
            "post_attn_layernorm": ("mlp.gate", "mlp.up"),
        },
        v_out=("self_attn.v", "self_attn.out"),
        let_scales=scales,
    )
    updated = dict(block.named_parameters())
    for name, original in before.items():
        if name.startswith("input_layernorm."):
            expected = (original.float() / scales["input_layernorm"]).to(dtype)
        elif name.startswith("post_attn_layernorm."):
            expected = (original.float() / scales["post_attn_layernorm"]).to(dtype)
        elif name == "self_attn.q.weight" or name == "self_attn.k.weight":
            expected = (original.float() * scales["input_layernorm"][None, :]).to(dtype)
        elif name == "self_attn.v.weight":
            first = (original.float() * scales["input_layernorm"][None, :]).to(dtype)
            expected = (first.float() / scales["self_attn.v"][:, None]).to(dtype)
        elif name == "self_attn.v.bias":
            expected = (original.float() / scales["self_attn.v"]).to(dtype)
        elif name == "self_attn.out.weight":
            expected = (original.float() * scales["self_attn.v"][None, :]).to(dtype)
        elif name.startswith("mlp.gate.") or name.startswith("mlp.up."):
            expected = (original.float() * scales["post_attn_layernorm"][None, :]).to(dtype)
        else:
            expected = original
        assert torch.equal(updated[name].detach(), expected), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_fold_let_scales_large_linear_scratch_bounded():
    hidden = 2048

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden)
            self.self_attn = nn.Module()
            self.self_attn.q = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.out = nn.Linear(hidden, hidden, bias=False)
            self.post_attn_layernorm = nn.LayerNorm(hidden)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(hidden, hidden, bias=False)
            self.mlp.up = nn.Linear(hidden, hidden, bias=False)

    def setup():
        torch.manual_seed(0)
        device = torch.device("cuda")
        block = _Block().to(device=device, dtype=torch.float16)
        scales = {
            "input_layernorm": torch.ones(hidden, device=device),
            "post_attn_layernorm": torch.ones(hidden, device=device),
            "self_attn.v": torch.ones(hidden, device=device),
        }

        def run():
            fold_let_scales(
                block,
                norm_groups={
                    "input_layernorm": (
                        "self_attn.q",
                        "self_attn.k",
                        "self_attn.v",
                    ),
                    "post_attn_layernorm": ("mlp.gate", "mlp.up"),
                },
                v_out=("self_attn.v", "self_attn.out"),
                let_scales=scales,
            )

        return run

    report = measure_peak_memory(setup=setup, device="cuda")
    # Six 2048x2048 half linears total 48 MiB. Transforming one target at a
    # time peaks near 52 MiB above the block; accumulating all replacements
    # before committing would exceed 80 MiB.
    report.assert_within(
        64 * MIB, label="fold_let_scales", include_returned=False
    )


def test_clone_block_is_private_float32_copy():
    torch.manual_seed(41)
    block = _ToyBlock().half()
    source = {name: tensor.detach().clone() for name, tensor in block.named_parameters()}
    clone = _clone_block(block, torch.device("cpu"))
    source_ptrs = {tensor.data_ptr() for tensor in block.parameters()}
    for name, tensor in clone.named_parameters():
        assert tensor.dtype == torch.float32
        assert not tensor.requires_grad
        assert tensor.data_ptr() not in source_ptrs
        assert torch.equal(tensor, source[name].float())


def test_fake_quant_forward_peak_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.quantization.omniquant import fake_quant_weight
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
torch.set_num_threads(4)
torch.manual_seed(0)
w = torch.randn(4096, 4096)
lo = torch.rand(4096, 32)
up = torch.rand(4096, 32)
def run():
    wg = w.detach().requires_grad_(True)
    lg = lo.detach().requires_grad_(True)
    ug = up.detach().requires_grad_(True)
    return fake_quant_weight(
        wg, bits=4, group_size=128, low_factor=lg, up_factor=ug,
        learn=True, replay_dtype=torch.float16,
    )
result = run()
del result
gc.collect()
base = rss()
peak = [base]
stop = [False]
def sampler():
    while not stop[0]:
        value = rss()
        if value > peak[0]:
            peak[0] = value
        time.sleep(0.001)
thread = threading.Thread(target=sampler)
thread.start()
result = run()
stop[0] = True
thread.join()
assert torch.isfinite(result.quantized).all()
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    # Unbounded full planes peak near 700 MiB; tiled scratch stays under 380 MiB.
    assert peak_kb < 380 * 1024, f"CPU peak {peak_kb / 1024:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_fake_quant_forward_peak_bounded_cuda():
    torch.manual_seed(0)
    device = torch.device("cuda")
    rows, cols = 4096, 4096
    weight = torch.randn(rows, cols, device=device)
    low = torch.rand(rows, cols // 128, device=device)
    up = torch.rand(rows, cols // 128, device=device)

    def run():
        return fake_quant_weight(
            weight.detach().requires_grad_(),
            bits=4,
            group_size=128,
            low_factor=low.detach().requires_grad_(),
            up_factor=up.detach().requires_grad_(),
            learn=True,
            replay_dtype=torch.float16,
        )

    result = run()
    del result
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert torch.isfinite(result.quantized).all()
    # Unbounded full planes peak near 714 MiB; tiled scratch stays under 360 MiB.
    assert peak < 360 * MIB, f"CUDA peak {peak / MIB:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_trainer_peak_bounded_cuda():
    class _Block(nn.Module):
        def __init__(self, hidden, mlp):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden)
            self.self_attn = nn.Module()
            self.self_attn.q = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.out = nn.Linear(hidden, hidden, bias=False)
            self.post_attn_layernorm = nn.LayerNorm(hidden)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(hidden, mlp, bias=False)
            self.mlp.up = nn.Linear(hidden, mlp, bias=False)
            self.mlp.down = nn.Linear(mlp, hidden, bias=False)

        def forward(self, x):
            normed = self.input_layernorm(x)
            value = self.self_attn.v(normed)
            hidden = x + self.self_attn.out(value)
            normed2 = self.post_attn_layernorm(hidden)
            gate = self.mlp.gate(normed2)
            up = self.mlp.up(normed2)
            return hidden + self.mlp.down(torch.nn.functional.silu(gate) * up)

    def setup():
        torch.manual_seed(0)
        device = torch.device("cuda")
        hidden, mlp, seq = 1024, 2048, 32
        block = _Block(hidden, mlp).to(device)
        x = torch.randn(1, seq, hidden, device=device)
        inputs = [[x], [x * 0.5]]
        with torch.no_grad():
            outputs = [[block(x)], [block(x * 0.5)]]
        targets = {
            path: {"bits": 4, "group_size": 128}
            for path in (
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.out",
                "mlp.gate",
                "mlp.up",
                "mlp.down",
            )
        }
        norm_groups = {
            "input_layernorm": ("self_attn.q", "self_attn.k", "self_attn.v"),
            "post_attn_layernorm": ("mlp.gate", "mlp.up"),
        }

        def run():
            trainer = OmniQuantBlockTrainer(
                block,
                targets=targets,
                norm_groups=norm_groups,
                v_out=("self_attn.v", "self_attn.out"),
                lwc=True,
                let=False,
                alpha=0.5,
                group_size=128,
            )
            trainer.train(
                inputs=inputs,
                outputs=outputs,
                epochs=1,
                lwc_lr=1e-2,
                let_lr=1e-2,
                weight_decay=0.0,
            )

        return run

    report = measure_peak_memory(
        setup=setup,
        baseline_matmul_shapes=[((32, 1024), (1024, 2048), torch.float32)],
        device="cuda",
    )
    # Full-plane autograd peaks near 211 MiB; tiled training stays below the
    # backend-calibrated bound.
    allowance = 120 * MIB if torch.version.hip is not None else 168 * MIB
    report.assert_within(allowance, label="OmniQuant trainer")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize(
    ("let", "allowance_mib"),
    [(False, 470), (True, 600)],
)
def test_trainer_large_block_peak_bounded_cuda(let, allowance_mib):
    class _Block(nn.Module):
        def __init__(self, hidden, mlp):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden)
            self.self_attn = nn.Module()
            self.self_attn.q = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.out = nn.Linear(hidden, hidden, bias=False)
            self.post_attn_layernorm = nn.LayerNorm(hidden)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(hidden, mlp, bias=False)
            self.mlp.up = nn.Linear(hidden, mlp, bias=False)
            self.mlp.down = nn.Linear(mlp, hidden, bias=False)

        def forward(self, x):
            normed = self.input_layernorm(x)
            value = self.self_attn.v(normed)
            hidden = x + self.self_attn.out(value)
            normed2 = self.post_attn_layernorm(hidden)
            gate = self.mlp.gate(normed2)
            up = self.mlp.up(normed2)
            return hidden + self.mlp.down(torch.nn.functional.silu(gate) * up)

    def setup():
        torch.manual_seed(0)
        device = torch.device("cuda")
        hidden, mlp, seq = 2048, 4096, 32
        block = _Block(hidden, mlp).to(device)
        x = torch.randn(1, seq, hidden, device=device)
        inputs = [[x]]
        with torch.no_grad():
            outputs = [[block(x)]]
        targets = {
            path: {"bits": 4, "group_size": 128}
            for path in (
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.out",
                "mlp.gate",
                "mlp.up",
                "mlp.down",
            )
        }
        norm_groups = {
            "input_layernorm": ("self_attn.q", "self_attn.k", "self_attn.v"),
            "post_attn_layernorm": ("mlp.gate", "mlp.up"),
        }

        def run():
            trainer = OmniQuantBlockTrainer(
                block,
                targets=targets,
                norm_groups=norm_groups,
                v_out=("self_attn.v", "self_attn.out"),
                lwc=True,
                let=let,
                alpha=0.5,
                group_size=128,
            )
            trainer.train(
                inputs=inputs,
                outputs=outputs,
                epochs=1,
                lwc_lr=1e-2,
                let_lr=1e-2,
                weight_decay=0.0,
            )

        return run

    report = measure_peak_memory(
        setup=setup,
        baseline_matmul_shapes=[((32, 2048), (2048, 4096), torch.float32)],
        device="cuda",
    )
    report.assert_within(allowance_mib * MIB, label="OmniQuant large trainer")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_clone_block_peak_bounded_cuda():
    class _Block(nn.Module):
        def __init__(self, hidden, mlp):
            super().__init__()
            self.q = nn.Linear(hidden, hidden, bias=False)
            self.k = nn.Linear(hidden, hidden, bias=False)
            self.v = nn.Linear(hidden, hidden, bias=False)
            self.out = nn.Linear(hidden, hidden, bias=False)
            self.gate = nn.Linear(hidden, mlp, bias=False)
            self.up = nn.Linear(hidden, mlp, bias=False)
            self.down = nn.Linear(mlp, hidden, bias=False)

    device = torch.device("cuda")
    torch.manual_seed(0)
    block = _Block(2048, 4096).to(device).half()
    _clone_block(_Block(8, 16).to(device).half(), device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    clone = _clone_block(block, device)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert clone.q.weight.dtype == torch.float32
    # Full source-dtype copy plus float32 copy peaks near 208 MiB; direct
    # float32 materialization stays under 185 MiB.
    assert peak < 185 * MIB, f"clone peak {peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_weight_peaks_avoid_full_plane_copies(monkeypatch, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    monkeypatch.setattr(processor_module, "_PEAK_CHUNK_ROWS", 64, raising=False)
    torch.manual_seed(11)
    rows, cols = 1024, 1024
    holder = nn.Module()
    holder.proj = nn.Linear(cols, rows, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        weight = torch.randn(rows, cols, device=device, dtype=dtype)
        weight[:, 0] = 0.0
        weight[:, 1] = -(weight[:, 1].abs() + 1.0)
        weight[0, :] = 0.0
        holder.proj.weight.copy_(weight)
    expected = holder.proj.weight.detach().float().abs().amax(dim=0)

    processor = object.__new__(OmniQuantProcessor)
    peak, peaks = _live_peak(
        lambda: processor._weight_peaks(
            pristine=holder,
            anchor_paths=["proj"],
        ),
        ignore=(holder.proj.weight,),
    )
    assert torch.equal(peaks["proj"], expected)
    # The old path cast the whole plane to float32 and then built a second
    # full-plane abs copy. The reduction now stays in 1-D.
    assert peak < 256 * 1024, f"weight peaks live peak {peak / 1024:.1f} KiB"
    if device == "cuda":
        cuda_device = torch.device("cuda", torch.cuda.current_device())
        cuda_peak = _cuda_peak_bytes(
            lambda: processor._weight_peaks(
                pristine=holder,
                anchor_paths=["proj"],
            ),
            cuda_device,
        )
        assert cuda_peak < 1024 * 1024, f"weight peaks CUDA peak {cuda_peak / MIB:.2f} MiB"


class _AnchorPristine(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Identity()

    def forward(self, x):
        self.proj(x)
        return x


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_activation_peaks_avoid_full_plane_copies(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(17)
    x = torch.randn(2, 256, 1024, device=device, dtype=dtype)
    processor = object.__new__(OmniQuantProcessor)
    processor.gptq_model = None
    expected = x.detach().reshape(-1, 1024).float().abs().amax(dim=0)

    peak, peaks = _live_peak(
        lambda: processor._collect_activation_peaks(
            pristine=_AnchorPristine(),
            anchor_paths=["proj"],
            clean_inputs=[[x]],
            layer_kwargs=[{}],
            attention_masks=None,
            position_ids=None,
            device=torch.device(device),
        ),
        ignore=(x,),
    )
    assert torch.equal(peaks["proj"], expected)
    input_bytes = x.numel() * x.element_size()
    # The replay clone is the only full-plane allocation the hook needs.
    assert peak <= input_bytes + 64 * 1024, f"activation peak {peak / 1024:.1f} KiB"
    if device == "cuda":
        cuda_device = torch.device("cuda", torch.cuda.current_device())
        cuda_peak = _cuda_peak_bytes(
            lambda: processor._collect_activation_peaks(
                pristine=_AnchorPristine(),
                anchor_paths=["proj"],
                clean_inputs=[[x]],
                layer_kwargs=[{}],
                attention_masks=None,
                position_ids=None,
                device=cuda_device,
            ),
            cuda_device,
        )
        assert cuda_peak <= input_bytes + 512 * 1024, (
            f"activation CUDA peak {cuda_peak / MIB:.2f} MiB"
        )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_activation_peaks_match_reference_with_masks_and_empty_batches(
    monkeypatch, dtype
):
    monkeypatch.setattr(processor_module, "_PEAK_CHUNK_ROWS", 1, raising=False)
    torch.manual_seed(23)
    device = torch.device("cpu")
    xs = [
        torch.randn(1, 4, 8, dtype=dtype),
        torch.randn(0, 8, dtype=dtype),
        torch.randn(2, 3, 8, dtype=dtype),
    ]
    keeps = [
        torch.tensor([True, False, True, False]),
        torch.empty(0, dtype=torch.bool),
        torch.tensor([[False, True, False], [True, False, True]]),
    ]
    masks = CapturedAttnMasks()
    for keep in keeps:
        masks.capture(torch.ones(1, 1, 1, 1), keep)

    processor = object.__new__(OmniQuantProcessor)
    processor.gptq_model = None
    peaks = processor._collect_activation_peaks(
        pristine=_AnchorPristine(),
        anchor_paths=["proj"],
        clean_inputs=[[x] for x in xs],
        layer_kwargs=[{} for _ in xs],
        attention_masks=masks,
        position_ids=None,
        device=device,
    )

    reference = None
    for x, keep in zip(xs, keeps):
        rows = x.detach().reshape(-1, x.shape[-1]).float()
        if keep.numel() == rows.shape[0]:
            rows = rows[keep.reshape(-1)]
        if rows.numel() == 0:
            continue
        peak = rows.abs().amax(dim=0)
        reference = peak if reference is None else torch.maximum(reference, peak)
    assert reference is not None
    assert torch.equal(peaks["proj"], reference)

    assert (
        processor._collect_activation_peaks(
            pristine=_AnchorPristine(),
            anchor_paths=["proj"],
            clean_inputs=[],
            layer_kwargs=[],
            attention_masks=None,
            position_ids=None,
            device=device,
        )
        == {}
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_clone_to_cross_device_copies_once():
    torch.manual_seed(29)
    x = torch.randn(2048, 2048)
    peak, cloned = _live_peak(
        lambda: _clone_to(x, torch.device("cuda")),
        ignore=(x,),
    )
    assert cloned.device.type == "cuda"
    assert torch.equal(cloned.cpu(), x)
    x.add_(1.0)
    assert not torch.equal(cloned.cpu(), x)
    size = x.numel() * x.element_size()
    assert peak <= int(size * 1.25), f"cross-device clone peak {peak / size:.2f}x input"


class _ProcessorBlock(nn.Module):
    def __init__(self, hidden, mlp, heads, kv_heads):
        super().__init__()
        head_dim = hidden // heads
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(hidden, heads * head_dim, bias=True)
        self.self_attn.k = nn.Linear(hidden, kv_heads * head_dim, bias=True)
        self.self_attn.v = nn.Linear(hidden, kv_heads * head_dim, bias=True)
        self.self_attn.out = nn.Linear(kv_heads * head_dim, hidden, bias=False)
        self.post_attn_layernorm = nn.LayerNorm(hidden)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, mlp, bias=False)
        self.mlp.up = nn.Linear(hidden, mlp, bias=False)
        self.mlp.down = nn.Linear(mlp, hidden, bias=False)

    def forward(self, x):
        normed = self.input_layernorm(x)
        value = self.self_attn.v(normed)
        hidden = x + self.self_attn.out(value)
        normed2 = self.post_attn_layernorm(hidden)
        gate = self.mlp.gate(normed2)
        up = self.mlp.up(normed2)
        return hidden + self.mlp.down(torch.nn.functional.silu(gate) * up)


def _processor_fixture(block):
    from types import SimpleNamespace

    roles = (
        ("q", "self_attn.q"),
        ("k", "self_attn.k"),
        ("v", "self_attn.v"),
        ("o", "self_attn.out"),
        ("gate", "mlp.gate"),
        ("up", "mlp.up"),
        ("down", "mlp.down"),
    )
    qcfg = SimpleNamespace(
        bits=4,
        group_size=32,
        lwc=True,
        let=False,
        alpha=0.5,
        epochs=1,
        lwc_lr=0.01,
        let_lr=0.01,
        weight_decay=0.0,
    )
    tasks = {}
    for role, path in roles:
        named = SimpleNamespace(
            layer_index=0,
            state={"projection_roles": (role,)},
            name=path,
            full_name=f"layers.0.{path}",
        )
        tasks[path] = {
            "module": named,
            "qcfg": SimpleNamespace(**vars(qcfg)),
            "fwd_counter": 0,
        }
    x = torch.randn(1, 4, 256, dtype=next(block.parameters()).dtype)
    with torch.no_grad():
        output = block(x)
    inputs = [[x]]
    outputs = [[output]]
    state = {
        "inputs": inputs,
        "targets": outputs,
        "kwargs": [{}],
        "attention_masks": None,
        "position_ids": None,
        "layer": block,
    }
    plan = SimpleNamespace(
        flagged=lambda kind: (
            ("input_layernorm", "post_attn_layernorm") if kind == "norm" else ()
        )
    )
    gptq_model = SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ),
        module_plan=lambda: plan,
    )
    processor = object.__new__(OmniQuantProcessor)
    processor.qcfg = SimpleNamespace(lpcd=None)
    processor.tasks = tasks
    processor.gptq_model = gptq_model
    processor._omni_lock = threading.Lock()
    processor._omni_pristine = {0: block}
    processor._omni_layer_state = {0: state}
    processor._omni_results = {}
    processor._omni_fold_meta = {}
    processor._omni_clean_layer_inputs = {0: inputs}
    return processor, x, output


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_processor_results_avoid_duplicate_full_planes(monkeypatch, dtype):
    torch.manual_seed(31)
    block = _ProcessorBlock(hidden=256, mlp=512, heads=4, kv_heads=2).to(dtype=dtype)
    processor, x, output = _processor_fixture(block)
    monkeypatch.setattr(omniquant, "_FAKE_QUANT_TILE_ELEMENTS", 65536, raising=False)

    peak, _ = _live_peak(
        lambda: processor._optimize_and_prepare_layer(0),
        ignore=(
            *block.parameters(),
            *block.buffers(),
            x,
            output,
        ),
    )
    results = processor._omni_results
    assert len(results) == 7
    for name, result in results.items():
        assert torch.isfinite(result["replay_weight"]).all(), name
        assert torch.isfinite(result["pack_wq"]).all(), name
        assert result["replay_weight"].dtype == dtype
        assert result["pack_wq"].dtype == torch.float32
        assert result["q_scales"].dtype == torch.float32
        assert result["q_zeros"].dtype == torch.float32
        assert result["q_g_idx"].dtype == torch.int32
        if dtype == torch.float32:
            # On CPU FP32 the replay copy and the packer's exact
            # reconstruction are the same freshly allocated tensor.
            assert result["replay_weight"].data_ptr() == result["pack_wq"].data_ptr()
        else:
            assert torch.equal(
                result["replay_weight"],
                result["pack_wq"].to(dtype=dtype),
            )
    # The training copy is released before result planes are built, and the
    # packer/replay copies share the freshly quantized planes instead of
    # cloning them again.
    assert peak < 7.5 * MIB, f"processor result peak {peak / MIB:.2f} MiB"
