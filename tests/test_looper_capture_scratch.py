# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Looper capture scratch stays bounded for fully kept calibration batches.

The generic masked hook, GPTQ per-sample capture, AWQ host staging, and
calibration row selection used to materialize a full boolean-gather copy even
when every calibration position was kept.  AWQ's routed-expert padding scan
also built a full-size ``feature != 0`` boolean plane before reducing it.
These tests pin the zero-copy all-kept views, the mixed-mask control, and the
direct reduction used for routed rows.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
from torch.nn import Embedding, Linear

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.loop_processor import LoopProcessor
from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.attn_mask import apply_keep_mask_bt
from gptqmodel.utils.looper_helpers import bind_processor_masks


def _storage_ptr(tensor):
    return tensor.untyped_storage().data_ptr()


def _bind(processor, mask, padding=None):
    bind_processor_masks(processor, mask, padding_mask=mask if padding is None else padding)


@pytest.mark.parametrize(
    "mask,padding,expected_all_kept,expected_has_padding",
    [
        (
            torch.ones(2, 4, dtype=torch.bool),
            None,
            True,
            False,
        ),
        (
            torch.tensor([[True, True, True, True], [True, False, True, False]]),
            None,
            False,
            True,
        ),
    ],
)
def test_bind_processor_masks_publishes_all_kept_flags(mask, padding, expected_all_kept, expected_has_padding):
    processor = SimpleNamespace()
    _bind(processor, mask, padding)
    tls = processor._mask_tls

    assert tls.value is mask
    assert tls.all_kept is expected_all_kept
    assert tls.mask_has_padding is expected_has_padding
    assert tls.sample_has_tokens == [bool(row.any()) for row in mask]
    assert tls.sample_all_kept == [bool(row.all()) for row in mask]


def test_bind_processor_masks_keeps_padding_flag_for_excluded_sinks():
    """Calibration rows exclude a sink; padding-only rows stay fully kept."""

    processor = SimpleNamespace()
    padding = torch.ones(1, 4, dtype=torch.bool)
    calibration = padding.clone()
    calibration[0, 0] = False
    bind_processor_masks(processor, calibration, padding_mask=padding)
    tls = processor._mask_tls

    assert tls.all_kept is False
    assert tls.sample_all_kept == [False]
    assert tls.mask_has_padding is False


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_apply_keep_mask_bt_all_kept_is_a_storage_view(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    x = torch.arange(2 * 3 * 4, device=device, dtype=torch.float32).reshape(2, 3, 4)
    keep = torch.ones(2, 3, dtype=torch.bool, device=device)

    kept = apply_keep_mask_bt(x, keep, all_kept=True)

    assert tuple(kept.shape) == (6, 4)
    assert kept.is_contiguous()
    assert _storage_ptr(kept) == _storage_ptr(x)
    torch.testing.assert_close(kept, x.reshape(6, 4))

    # Control: the general boolean-gather path still selects the same rows.
    gathered = apply_keep_mask_bt(x, keep)
    assert _storage_ptr(gathered) != _storage_ptr(x)
    torch.testing.assert_close(gathered, kept)


def test_masked_hook_wrapper_passes_all_kept_flag(monkeypatch):
    """The generic hook wrapper must publish the zero-copy flag to the helper."""

    x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    mask = torch.ones(2, 3, dtype=torch.bool)
    processor = SimpleNamespace()
    _bind(processor, mask)

    looper = object.__new__(ModuleLooper)
    looper.gptq_model = SimpleNamespace(quant_region_timer=None)
    looper._get_processor_hooks_paused = lambda _processor: False
    looper._get_processor_mask = lambda p: p._mask_tls.value

    seen = {}
    wrapper = looper._masked_hook_wrapper(
        processor,
        lambda module, inputs, output: seen.setdefault("input", inputs[0]),
        "test_hook",
    )
    wrapper(object(), (x,), None)

    assert tuple(seen["input"].shape) == (6, 4)
    assert _storage_ptr(seen["input"]) == _storage_ptr(x)


def _gptq_processor(task, mask):
    processor = GPTQProcessor.__new__(GPTQProcessor)
    processor.tasks = {"linear": task}
    processor._batch_tls = SimpleNamespace(index=7)
    processor._mask_tls = threading.local()
    processor.qcfg = None
    processor._activation_headroom_probe = False
    processor.preserve_batch_keep_mask = True
    _bind(processor, mask)
    return processor


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gptq_all_kept_sample_capture_uses_a_view(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    layer = Linear(8, 8, bias=False, device=device)
    task = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=2))
    processor = _gptq_processor(task, torch.ones(2, 4, dtype=torch.bool, device=device))
    x = torch.randn(2, 4, 8, device=device)
    out = layer(x)

    captured = []
    original = task.add_batch

    def spy(inp, out_arg, batch_index=None):
        captured.append((inp, out_arg, batch_index))
        return original(inp, out_arg, batch_index=batch_index)

    task.add_batch = spy
    processor.pre_process_fwd_hook("linear")(layer, (x,), out)

    assert len(captured) == 2
    for index, (inp, out_arg, batch_index) in enumerate(captured):
        assert tuple(inp.shape) == (1, 4, 8)
        assert inp.is_contiguous()
        assert _storage_ptr(inp) == _storage_ptr(x)
        assert out_arg is None
        assert batch_index == 7
        torch.testing.assert_close(inp, x[index : index + 1])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gptq_mixed_mask_only_copies_padded_samples(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    layer = Linear(8, 8, bias=False, device=device)
    task = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=2))
    mask = torch.tensor([[True, True, True, True], [True, False, True, False]], device=device)
    processor = _gptq_processor(task, mask)
    x = torch.randn(2, 4, 8, device=device)
    out = layer(x)

    captured = []
    original = task.add_batch

    def spy(inp, out_arg, batch_index=None):
        captured.append(inp)
        return original(inp, out_arg, batch_index=batch_index)

    task.add_batch = spy
    processor.pre_process_fwd_hook("linear")(layer, (x,), out)

    assert len(captured) == 2
    assert _storage_ptr(captured[0]) == _storage_ptr(x)
    torch.testing.assert_close(captured[0], x[0:1])
    assert _storage_ptr(captured[1]) != _storage_ptr(x)
    torch.testing.assert_close(captured[1], x[1:2, mask[1]])


def test_gptq_embedding_all_kept_capture_uses_a_view():
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    mask = torch.ones(2, 3, dtype=torch.bool)
    embedding = Embedding(10, 8)
    task = SimpleNamespace(
        module=embedding,
        needs_module_output=False,
        add_batch=lambda *args, **kwargs: None,
    )
    processor = GPTQProcessor.__new__(GPTQProcessor)
    processor.tasks = {"embed": task}
    processor._batch_tls = SimpleNamespace(index=0)
    processor._mask_tls = threading.local()
    processor.qcfg = None
    processor._activation_headroom_probe = False
    _bind(processor, mask)

    seen = []
    task.add_batch = lambda inp, out, batch_index=None: seen.append((inp, out, batch_index))
    processor.pre_process_fwd_hook("embed")(embedding, (ids,), None)

    assert len(seen) == 1
    inp, out, batch_index = seen[0]
    assert batch_index == 0
    assert out is None
    assert _storage_ptr(inp) == _storage_ptr(ids)
    torch.testing.assert_close(inp, ids)


def test_gptq_flattened_all_kept_capture_uses_views():
    x = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(10, 4)
    mask = torch.ones(2, 5, dtype=torch.bool)
    task = SimpleNamespace(
        module=Linear(4, 4, bias=False),
        needs_module_output=False,
        add_batch=lambda *args, **kwargs: None,
    )
    processor = GPTQProcessor.__new__(GPTQProcessor)
    processor.tasks = {"linear": task}
    processor._batch_tls = SimpleNamespace(index=3)
    processor._mask_tls = threading.local()
    processor.qcfg = None
    processor._activation_headroom_probe = False
    _bind(processor, mask)

    seen = []
    task.add_batch = lambda inp, out, batch_index=None: seen.append((inp, out, batch_index))
    processor.pre_process_fwd_hook("linear")(task.module, (x,), None)

    assert len(seen) == 2
    for sample_index, (inp, out, batch_index) in enumerate(seen):
        assert batch_index == 3
        assert out is None
        assert tuple(inp.shape) == (5, 4)
        assert inp.is_contiguous()
        assert _storage_ptr(inp) == _storage_ptr(x)
        torch.testing.assert_close(inp, x[sample_index * 5 : (sample_index + 1) * 5])


def test_gptq_routed_padding_scan_uses_direct_any_reduction():
    x = torch.randn(5, 8)
    x[1] = 0
    x[2, 0] = float("nan")
    x[3, 0] = float("inf")
    x[4] = -0.0
    mask = torch.tensor([[True, True, False], [True, False, False]])
    processor = GPTQProcessor.__new__(GPTQProcessor)
    task = SimpleNamespace(
        module=Linear(8, 8, bias=False),
        needs_module_output=False,
        add_batch=lambda *args, **kwargs: None,
    )
    processor.tasks = {"routed": task}
    processor._batch_tls = SimpleNamespace(index=0)
    processor._mask_tls = threading.local()
    processor.qcfg = None
    processor._activation_headroom_probe = False
    processor._moe_affinity = None
    processor._routed_sink_weight_warned = True
    _bind(processor, mask)

    seen = []
    seen_ops = []
    task.add_batch = lambda inp, out, batch_index=None: seen.append(inp)

    class _RecordOps(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    with _RecordOps():
        processor.pre_process_fwd_hook("routed")(task.module, (x,), None)

    assert len(seen) == 1
    assert not any(name.startswith("aten.ne") for name in seen_ops), seen_ops
    assert any(name.startswith("aten.any") for name in seen_ops), seen_ops
    expected = x[[0, 2, 3]]
    torch.testing.assert_close(seen[0], expected, equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_awq_all_kept_capture_uses_a_flattened_view(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    processor = object.__new__(AWQProcessor)
    processor._mask_tls = threading.local()
    mask = torch.ones(2, 3, dtype=torch.bool, device=device)
    _bind(processor, mask)
    x = torch.arange(2 * 3 * 4, dtype=torch.float32, device=device).reshape(2, 3, 4)

    flattened = processor._apply_active_keep_mask_to_feature(x)

    assert tuple(flattened.shape) == (6, 4)
    assert _storage_ptr(flattened) == _storage_ptr(x)
    torch.testing.assert_close(flattened, x.reshape(6, 4))

    flat_input = x.reshape(6, 4)
    kept = processor._apply_active_keep_mask_to_feature(flat_input)
    assert _storage_ptr(kept) == _storage_ptr(flat_input)
    torch.testing.assert_close(kept, flat_input)


def test_awq_masked_capture_still_filters_padded_rows():
    processor = object.__new__(AWQProcessor)
    processor._mask_tls = threading.local()
    mask = torch.tensor([[True, False, True], [True, True, False]])
    _bind(processor, mask)
    x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)

    flattened = processor._apply_active_keep_mask_to_feature(x)

    assert _storage_ptr(flattened) != _storage_ptr(x)
    torch.testing.assert_close(flattened, x[mask])
    torch.testing.assert_close(
        flattened,
        x.reshape(-1, 4)[mask.reshape(-1)],
    )


def test_awq_routed_padding_scan_uses_direct_any_reduction():
    processor = object.__new__(AWQProcessor)
    processor._mask_tls = threading.local()
    mask = torch.tensor([[True, True, False], [True, False, False]])
    _bind(processor, mask)
    x = torch.randn(5, 8)
    x[1] = 0
    x[2, 0] = float("nan")
    x[3, 0] = float("inf")
    x[4] = -0.0

    seen_ops = []

    class _RecordOps(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    with _RecordOps():
        kept = processor._drop_padding_only_rows(x)

    assert not any(name.startswith("aten.ne") for name in seen_ops), seen_ops
    assert any(name.startswith("aten.any") for name in seen_ops), seen_ops
    torch.testing.assert_close(kept, x[[0, 2, 3]], equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_calibration_rows_all_kept_returns_input_without_gather(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    processor = object.__new__(LoopProcessor)
    processor._mask_tls = threading.local()
    mask = torch.ones(2, 4, dtype=torch.bool, device=device)
    _bind(processor, mask)
    flat = torch.randn(8, 6, device=device)

    result = processor.calibration_rows(flat)

    assert result is flat
    assert _storage_ptr(result) == _storage_ptr(flat)


def test_calibration_rows_mixed_mask_still_filters():
    processor = object.__new__(LoopProcessor)
    processor._mask_tls = threading.local()
    mask = torch.tensor([[True, False], [True, True]])
    _bind(processor, mask)
    flat = torch.arange(16, dtype=torch.float32).reshape(4, 4)

    result = processor.calibration_rows(flat)

    assert _storage_ptr(result) != _storage_ptr(flat)
    torch.testing.assert_close(result, flat[[0, 2, 3]])


def test_awq_cpu_host_capture_owns_storage_when_all_rows_kept():
    processor = object.__new__(AWQProcessor)
    processor.lock = threading.Lock()
    processor._batch_tls = threading.local()
    processor._batch_tls.index = 0
    processor._mask_tls = threading.local()
    processor._capture_host_cache = {}
    processor._capture_sampled_cache = {}
    processor._capture_host_batch = None
    mask = torch.ones(2, 3, dtype=torch.bool)
    _bind(processor, mask)
    x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)

    host = processor._materialize_host_feature(x)

    assert tuple(host.shape) == (1, 6, 4)
    assert _storage_ptr(host) != _storage_ptr(x)
    torch.testing.assert_close(host[0], x.reshape(6, 4))
