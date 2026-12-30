# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SliM-LLM quantization and inference scratch bounds and parity."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
from gptqmodel.quantization.slim_llm import (
    fit_slim_llm_weight,
    quantize_slim_llm_group,
    select_slim_llm_bits,
)
from gptqmodel.quantization.slim_llm_codec import pack_grouped_codes


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)


class AllocationTracker(TorchDispatchMode):
    """Track fresh tensor storages allocated inside the mode."""

    def __init__(self, *, target_numel=None, target_dtype=None):
        super().__init__()
        self.target_numel = target_numel
        self.target_dtype = target_dtype
        self._live = {}
        self._full = {}
        self.total_full = 0
        self.max_live_full = 0
        self.max_numel = 0
        self.peak_bytes = 0

    def _clean(self):
        for ptr in [p for p, ref in self._live.items() if ref() is None]:
            del self._live[ptr]
        for ptr in [p for p, ref in self._full.items() if ref() is None]:
            del self._full[ptr]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self._clean()
        for tensor in _iter_tensors(output):
            if tensor.numel() == 0 or tensor._base is not None:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._live:
                continue
            self._live[ptr] = weakref.ref(storage)
            if self.target_dtype is not None and tensor.dtype == self.target_dtype:
                self.max_numel = max(self.max_numel, tensor.numel())
            if (
                self.target_numel is not None
                and tensor.dtype == self.target_dtype
                and tensor.numel() == self.target_numel
                and storage.nbytes() == tensor.numel() * tensor.element_size()
            ):
                self.total_full += 1
                self._full[ptr] = weakref.ref(storage)
        self.max_live_full = max(self.max_live_full, len(self._full))
        self.peak_bytes = max(
            self.peak_bytes,
            sum(self._live[p]() is not None and self._live[p]().nbytes() or 0 for p in self._live),
        )
        return output


def _packed_module(device, dtype=torch.float16, in_features=128, out_features=128):
    torch.manual_seed(51)
    weight = torch.randn(out_features, in_features)
    result = fit_slim_llm_weight(
        weight,
        bits=3,
        group_size=8,
        use_sba=False,
        use_sqc=False,
        tau_steps=1,
        use_fused_block=False,
    )
    linear = torch.nn.Linear(in_features, out_features, bias=True)
    with torch.no_grad():
        linear.weight.copy_(weight)
        linear.bias.copy_(torch.randn(out_features))
    module = SlimLLMLinear(
        bits=result.base_bits,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=result.group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    module.pack(linear=linear.to(device), slim_result=result)
    return module


def test_fit_bounds_full_size_fp32_weight_planes():
    """SBA and encoding must not hold multiple full-weight FP32 planes."""

    torch.manual_seed(0)
    out_features, in_features = 1024, 512
    weight = torch.randn(out_features, in_features)
    activation = torch.randn(16, in_features)
    hessian = (2.0 / activation.shape[0]) * (activation.t() @ activation)
    tracker = AllocationTracker(target_numel=out_features * in_features, target_dtype=torch.float32)
    with tracker:
        result = fit_slim_llm_weight(
            weight,
            hessian=hessian,
            activation=activation,
            bits=3,
            group_size=128,
            use_sba=True,
            use_sqc=True,
            tau_steps=4,
            damp_percent=0.01,
            sba_tokens=16,
            use_fused_block=False,
        )
    assert result.codes.numel() > 0
    # The owned FP32 working plane is reused for the quantized weight and the
    # SBA search keeps one candidate plane.  Full-size validation masks and
    # per-width quantized copies are bounded instead.
    assert tracker.total_full <= 3
    assert tracker.max_live_full <= 2


def test_sqc_row_chunks_bound_tau_search_scratch():
    """The SQC tau search must not materialize whole-row candidate planes."""

    torch.manual_seed(0)
    rows, columns = 8192, 128
    values = torch.randn(rows, columns)
    tracker = AllocationTracker(target_dtype=torch.float32)
    with tracker:
        codes, scales, zeros = quantize_slim_llm_group(
            values,
            bits=3,
            use_sqc=True,
            salience_weight=1.0,
            tau_radius=0.1,
            tau_steps=4,
        )
    assert codes.shape == values.shape
    assert scales.shape == (rows,)
    assert zeros.shape == (rows,)
    # Old whole-row tau blocks held 9 * 8192 * 128 = 9,437,184 FP32 elements
    # and ~158 MiB live.  Row chunks cap one block at 4M elements / ~43 MiB.
    assert tracker.max_numel <= 4 << 20
    assert tracker.peak_bytes <= 64 << 20


@pytest.mark.parametrize("device", DEVICES)
def test_prefill_forward_bounds_full_size_fp32_planes(device):
    """Prefill forward must not stage whole-batch FP32 input and output."""

    module = _packed_module(device)
    rows = 1024
    x = torch.randn(rows, module.in_features, dtype=torch.float16, device=device)
    tracker = AllocationTracker(target_numel=rows * module.in_features, target_dtype=torch.float32)
    with torch.inference_mode(), tracker:
        output = module(x)
    assert output.shape == (rows, module.out_features)
    assert output.dtype == torch.float16
    assert tracker.total_full == 0
    assert tracker.max_live_full == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_prefill_chunked_forward_matches_single_chunk_and_oracle(device, dtype, monkeypatch):
    module = _packed_module(device, dtype=dtype)
    rows = 1024
    x = torch.randn(rows, module.in_features, dtype=dtype, device=device)
    with torch.inference_mode():
        chunked = module(x)
        monkeypatch.setattr(SlimLLMLinear, "ACTIVATION_CHUNK_VALUES", 1 << 30, raising=False)
        single = module(x)
    assert torch.equal(chunked, single)
    weight = module.dequantize_weight(torch.float32)
    expected = (x.reshape(rows, module.in_features).to(torch.float32) @ weight.t() + module.bias).to(dtype)
    assert torch.equal(chunked, expected)


def _simple_quantize_reference(values, bits):
    if bits == 1:
        center = values.mean(dim=1, keepdim=True)
        scale = (values - center).abs().mean(dim=1, keepdim=True)
        codes = (values >= center).to(torch.float32)
        return center + (2.0 * codes - 1.0) * scale
    zeros = torch.zeros(1, 1, device=values.device, dtype=values.dtype)
    minimum = torch.minimum(values.amin(dim=1, keepdim=True), zeros)
    maximum = torch.maximum(values.amax(dim=1, keepdim=True), zeros)
    span = maximum - minimum
    zero_rows = span == 0
    safe = torch.where(zero_rows, torch.ones_like(span), span)
    max_code = (1 << bits) - 1
    scale = safe / float(max_code)
    zero = torch.round(-minimum / scale)
    codes = torch.clamp(torch.round(values / scale) + zero, 0, max_code)
    decoded = scale * (codes - zero)
    return torch.where(zero_rows, torch.zeros_like(decoded), decoded)


def _kl_reference(reference, candidate):
    target_log_probs = torch.log_softmax(reference, dim=-1)
    candidate_log_probs = torch.log_softmax(candidate, dim=-1)
    target_probs = target_log_probs.exp()
    kl = (target_probs * (target_log_probs - candidate_log_probs)).sum(dim=-1)
    return float(kl.mean().item())


def test_sba_in_place_candidate_matches_cat_oracle():
    torch.manual_seed(9)
    weight = torch.randn(6, 24)
    activation = torch.randn(12, 24)
    bits, group_size = 2, 8
    actual, stats = select_slim_llm_bits(
        weight,
        hessian=None,
        activation=activation,
        bits=bits,
        group_size=group_size,
    )
    lengths = [group_size] * (weight.shape[1] // group_size)
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    scores = torch.stack(
        [weight[:, offsets[i] : offsets[i + 1]].to(torch.float32).square().mean() for i in range(len(lengths))]
    )
    order = torch.argsort(scores, stable=True).tolist()
    x = activation.to(torch.float32)
    reference = x @ weight.t()
    quantized = {
        width: [_simple_quantize_reference(weight[:, offsets[i] : offsets[i + 1]], width) for i in range(len(lengths))]
        for width in (bits - 1, bits, bits + 1)
    }
    groups = len(lengths)
    max_pairs = groups // 2
    candidate_groups = [group.clone() for group in quantized[bits]]
    kl_values = [_kl_reference(reference, x @ torch.cat(candidate_groups, dim=1).t())]
    best_p, best_kl = 0, kl_values[0]
    for p in range(1, max_pairs + 1):
        low, high = order[p - 1], order[groups - p]
        candidate_groups[low] = quantized[bits - 1][low]
        candidate_groups[high] = quantized[bits + 1][high]
        kl = _kl_reference(reference, x @ torch.cat(candidate_groups, dim=1).t())
        kl_values.append(kl)
        if kl < best_kl:
            best_p, best_kl = p, kl
    expected = torch.full((groups,), bits, dtype=torch.uint8)
    if best_p:
        for index in order[:best_p]:
            expected[index] = bits - 1
        for index in order[groups - best_p :]:
            expected[index] = bits + 1
    assert torch.equal(actual, expected)
    assert stats["selected_p"] == best_p
    assert stats["kl_by_p"] == pytest.approx(kl_values)


def test_fit_streaming_pack_matches_grouped_pack_oracle():
    torch.manual_seed(21)
    out_features, in_features = 16, 24
    bits, group_size = 2, 8
    weight = torch.randn(out_features, in_features)
    result = fit_slim_llm_weight(
        weight,
        bits=bits,
        group_size=group_size,
        use_sba=False,
        use_sqc=False,
        tau_steps=1,
        use_fused_block=False,
    )
    max_code = (1 << bits) - 1
    group_codes = []
    start = 0
    for group_index in range(in_features // group_size):
        stop = start + group_size
        scale = result.scales[:, group_index].to(torch.float32).unsqueeze(1)
        zero = result.zeros[:, group_index].to(torch.float32).unsqueeze(1)
        codes = torch.clamp(torch.round(weight[:, start:stop] / scale) + zero, 0, max_code).to(torch.int64)
        group_codes.append(codes)
        start = stop
    expected = pack_grouped_codes(group_codes, [bits] * len(group_codes))
    assert torch.equal(result.codes, expected)
    assert torch.equal(result.decode(torch.float32), result.quantized_weight)
