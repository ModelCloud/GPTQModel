# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SliM-LLM quantization and inference scratch bounds and parity."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.slim_llm_processor import SlimLLMProcessor
from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
from gptqmodel.quantization.config import CalibrationConfig, SlimLLMConfig
from gptqmodel.quantization.slim_llm import (
    SlimLLM,
    fit_slim_llm_weight,
    quantize_slim_llm_group,
    select_slim_llm_bits,
)
from gptqmodel.quantization.slim_llm_codec import (
    SLIM_LLM_LAYOUT_VERSION,
    pack_codes,
    pack_grouped_codes,
    unpack_codes,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)


class AllocationTracker(TorchDispatchMode):
    """Track fresh tensor storages allocated inside the mode."""

    def __init__(self, *, target_numel=None, target_dtype=None, existing=()):
        super().__init__()
        self.target_numel = target_numel
        self.target_dtype = target_dtype
        self._existing = {
            tensor.untyped_storage().data_ptr()
            for tensor in _iter_tensors(existing)
            if isinstance(tensor, torch.Tensor)
        }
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
            if ptr in self._existing or ptr in self._live:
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


def _scalar_pack_row(row, bits):
    out = bytearray((len(row) * bits + 7) // 8)
    for column, value in enumerate(row):
        code = int(value)
        for bit in range(bits):
            if (code >> bit) & 1:
                position = column * bits + bit
                out[position // 8] |= 1 << (position % 8)
    return bytes(out)


class Conv1D(torch.nn.Module):
    def __init__(self, in_features, out_features, dtype, device):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(in_features, out_features, dtype=dtype, device=device)
        )
        self.nf = out_features


def _processor_replay_result(rows, cols, device):
    return SimpleNamespace(
        codes=torch.zeros(max(1, rows * cols // 4), dtype=torch.uint8, device=device),
        group_bits=torch.full(((cols + 127) // 128,), 3, dtype=torch.uint8, device=device),
        scales=torch.ones(rows, (cols + 127) // 128, dtype=torch.float16, device=device),
        zeros=torch.zeros(rows, (cols + 127) // 128, dtype=torch.float16, device=device),
        quantized_weight=None,
        in_features=cols,
        out_features=rows,
        base_bits=3,
        group_size=128,
        layout_version=SLIM_LLM_LAYOUT_VERSION,
        stats={"damp": 0.01},
    )


def _processor_for(result, *, calculate_w_wq_diff):
    class _Task:
        nsamples = 1

        def quantize(self):
            return result, 1.0, 0.0

        def free(self):
            pass

    processor = SlimLLMProcessor(
        tokenizer=None,
        qcfg=SlimLLMConfig(bits=3, group_size=128),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=calculate_w_wq_diff,
    )
    processor.tasks["proj"] = _Task()
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("conv1d", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_processor_replay_staging_matches_oracle_and_aliases_replay(device, conv1d, dtype):
    rows, cols = 13, 16
    generator = torch.Generator(device=device).manual_seed(97)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    original = torch.randn(
        (cols, rows) if conv1d else (rows, cols),
        generator=generator,
        dtype=dtype,
        device=device,
    )
    if conv1d:
        linear = Conv1D(cols, rows, dtype, device)
    else:
        linear = torch.nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    with torch.no_grad():
        linear.weight.copy_(original)
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    result = _processor_replay_result(rows, cols, device)
    result.quantized_weight = replay
    processor = _processor_for(result, calculate_w_wq_diff=True)

    processor.process(named)

    expected_replay = replay.to(dtype)
    if conv1d:
        expected_replay = expected_replay.t().contiguous()
    expected_diff = original.to(torch.float32) - expected_replay.to(torch.float32)
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    staged = named.state["wq"]
    assert staged.device == named.weight.device
    assert staged.untyped_storage().data_ptr() == named.weight.data.untyped_storage().data_ptr()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("conv1d", [False, True])
def test_processor_replay_staging_bounds_cast_and_diff_scratch(device, conv1d):
    rows, cols = 2048, 1024
    generator = torch.Generator(device=device).manual_seed(101)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    original = torch.randn(
        (cols, rows) if conv1d else (rows, cols),
        generator=generator,
        dtype=torch.float16,
        device=device,
    )
    if conv1d:
        linear = Conv1D(cols, rows, torch.float16, device)
    else:
        linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(original)
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    result = _processor_replay_result(rows, cols, device)
    result.quantized_weight = replay
    processor = _processor_for(result, calculate_w_wq_diff=True)

    tracker = AllocationTracker(existing=(original, linear.weight.data, replay))
    with tracker:
        processor.process(named)

    expected_replay = replay.to(torch.float16)
    if conv1d:
        expected_replay = expected_replay.t().contiguous()
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(
        named.state["w_wq_diff"],
        original.to(torch.float32) - expected_replay.to(torch.float32),
    )
    # Base stages a full fp16 replay copy, two full FP32 widening copies and
    # the FP32 difference (28 MiB for this shape); the bounded path owns only
    # the 8 MiB difference plane plus row-chunk temporaries (16 MiB here).
    assert tracker.peak_bytes < 20 << 20, f"{device} replay scratch {tracker.peak_bytes / 2**20:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_processor_overflow_rejects_without_mutating_source(device):
    rows, cols = 8, 16
    linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.fill_(1.0)
    before = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    result = _processor_replay_result(rows, cols, device)
    result.quantized_weight = torch.full(
        (rows, cols), 1e6, dtype=torch.float32, device=device
    )
    processor = _processor_for(result, calculate_w_wq_diff=False)
    with pytest.raises(ValueError, match="overflow the source dtype"):
        processor.process(named)
    assert torch.equal(linear.weight.data, before)


@pytest.mark.parametrize(
    "device,rows,cols",
    [
        ("cpu", 0, 16),
        ("cuda", 0, 16),
        ("cpu", 7, 64),
        ("cuda", 7, 64),
    ],
)
def test_processor_replay_empty_and_boundary_shapes(device, rows, cols):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("accelerator unavailable")
    generator = torch.Generator(device=device).manual_seed(113)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(torch.randn((rows, cols), generator=generator, dtype=torch.float16, device=device))
    original = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    result = _processor_replay_result(rows, cols, device)
    result.quantized_weight = replay
    processor = _processor_for(result, calculate_w_wq_diff=True)
    processor.process(named)
    expected_replay = replay.to(torch.float16)
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(
        named.state["w_wq_diff"],
        original.to(torch.float32) - expected_replay.to(torch.float32),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_loss_scratch_is_bounded_and_bitwise_equal(device):
    rows, cols, tokens = 1024, 512, 2048
    generator = torch.Generator(device=device).manual_seed(127)
    linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.float32, device=device)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
        )
    config = SlimLLMConfig(
        bits=3,
        group_size=128,
        use_sba=False,
        use_sqc=False,
        tau_steps=1,
        sba_tokens=tokens,
        offload=OffloadConfig(enabled=False),
    )
    task = SlimLLM(linear, qcfg=config)
    task.finalize_hessian = lambda target_device=None: None
    activation = torch.randn(
        (tokens, cols),
        generator=torch.Generator().manual_seed(131),
        dtype=torch.float32,
    )
    task._slim_batches = {0: activation}
    tracker = AllocationTracker(existing=(activation,))
    with tracker:
        result, _, loss = task.quantize()

    source = linear.weight.detach().to(torch.float32)
    device_activation = activation.to(device=device, dtype=torch.float32)
    target = device_activation @ source.t()
    fitted = device_activation @ result.quantized_weight.t()
    expected = float(((target - fitted) ** 2).mean().item())
    assert loss == expected
    # Base keeps target, fitted, difference and squared-difference planes
    # together (16 MiB extra at this shape); the in-place loss bounds them.
    assert tracker.peak_bytes < 30 << 20, f"{device} loss scratch {tracker.peak_bytes / 2**20:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_pack_codes_bounds_bit_plane_scratch(device):
    rows, columns, bits = 11008, 128, 3
    generator = torch.Generator(device=device).manual_seed(137)
    codes = torch.randint(
        0, 1 << bits, (rows, columns), generator=generator, dtype=torch.int64, device=device
    )
    tracker = AllocationTracker(existing=(codes,))
    with tracker:
        packed = pack_codes(codes, bits)
    assert torch.equal(unpack_codes(packed, columns, bits), codes)
    for row in (0, 8191, 8192, rows - 1):
        assert bytes(packed[row].tolist()) == _scalar_pack_row(codes[row].tolist(), bits)
    # Base holds int64 code, int32 plane and masked product planes for every
    # row at once (about 25 MiB here); row chunks bound the bit planes.
    assert tracker.peak_bytes < 16 << 20, f"{device} pack scratch {tracker.peak_bytes / 2**20:.1f} MiB"
