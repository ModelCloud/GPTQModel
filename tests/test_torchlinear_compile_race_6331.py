# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""#6331: a lazy inductor compile must not overlap an eager forward.

On standard Python builds, ``TorchLinear.post_init()`` installs a lazy
``torch.compile`` of its decode.
Inductor traces on the first call for a shape, and AOTAutograd's ``make_fx``
stage installs a ``torch.fx.Tracer``, which patches ``torch.nn.Module.__call__``
and ``__getattr__`` on the class itself for the duration of the trace. The
patch is process-global: an eager forward on another thread that runs inside
the window raises ``NameError: module is not installed as a submodule``.

The process-global state lock already separates compiled calls (readers) from
model construction (writer). A lazy compile is also state-mutating, so it must
take the writer and exclude every eager forward. Warm calls stay on the shared
reader side, so concurrent serving still overlaps.

These tests pin three contracts:

* a lazy compile takes the writer (the pre-fix path took only the reader),
* an eager model forward waits for an in-flight trace instead of raising, and
* a single-threaded ``generate()`` still works and still compiles.
"""

from __future__ import annotations

import threading
import time

import pytest
import torch

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, _model_global_state
from gptqmodel.models.loader import _ModelGlobalStateLock
from gptqmodel.nn_modules.qlinear.torch import (
    TorchLinear,
    _CompiledDequantizeWeight,
)
from gptqmodel.utils.model import find_modules
from gptqmodel.utils.python import is_free_threading_build
from gptqmodel.utils.torch import dynamo_traced_frames, torch_compile
from tests.test_model_load_lock_4204 import _write_tiny_rtn_checkpoint


pytest.importorskip("torch._dynamo")


def _double(value):
    return value * 2


class _RecordingLock(_ModelGlobalStateLock):
    """A real global-state lock that records which side a call takes."""

    def __init__(self):
        super().__init__()
        self.writer_entries = 0
        self.reader_entries = 0

    def acquire_write(self):
        self.writer_entries += 1
        return super().acquire_write()

    def reader(self):
        self.reader_entries += 1
        return super().reader()


@pytest.fixture
def tiny_model(tmp_path):
    try:
        checkpoint = _write_tiny_rtn_checkpoint(tmp_path)
    except Exception as exc:  # pragma: no cover - environment limitation
        pytest.skip(f"tiny TorchLinear checkpoint could not be built: {exc}")
    return GPTQModel.load(
        str(checkpoint),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.GPTQ_TORCH,
    )


def test_lazy_compile_takes_the_writer_side(monkeypatch):
    """The first call traces and must own the writer, not the shared reader."""

    lock = _RecordingLock()
    monkeypatch.setattr(_model_global_state, "_MODEL_GLOBAL_STATE_LOCK", lock)

    from torch._dynamo.backends.registry import lookup_backend

    eager_backend = lookup_backend("eager")
    sides = []

    def backend(graph_module, example_inputs):
        sides.append((lock.holds_writer(), lock.holds_reader()))
        return eager_backend(graph_module, example_inputs)

    compiled = torch_compile(_double, backend=backend)
    value = torch.ones(2)

    assert compiled(value).tolist() == [2.0, 2.0]
    assert sides == [(True, False)], (
        "the lazy compile did not hold the model-global-state writer; an eager "
        "forward in another thread would run inside make_fx's process-wide "
        "nn.Module.__call__ patch (#6331)"
    )
    assert lock.writer_entries == 1, "the compile did not take the writer entry"

    # A warm call is a dynamo cache hit: it only reads process state, so it
    # keeps the shared side and does not open another writer window.
    assert compiled(value).tolist() == [2.0, 2.0]
    assert lock.writer_entries == 1
    assert lock.reader_entries >= 2


def test_compile_writer_upgrades_and_restores_a_reader():
    """A compiled call nested in a model forward upgrades without leaking."""

    lock = _ModelGlobalStateLock()
    with lock.reader():
        assert lock.holds_reader()
        assert not lock.holds_writer()
        with lock.exclusive():
            assert lock.holds_writer()
            assert not lock.holds_reader()
            assert lock._readers == 0
        assert lock.holds_reader()
        assert not lock.holds_writer()
    assert lock._readers == 0
    assert lock._writer is None


def test_eager_forward_waits_out_a_trace(tiny_model, monkeypatch):
    """An eager forward must not run inside another thread's fx trace.

    The backend holds a real ``torch.fx.Tracer`` open while the eager thread
    calls the model. Pre-fix the eager forward has no reader and is executed
    inside the patched ``nn.Module.__call__`` window, raising ``NameError``.
    Post-fix it waits for the compile writer and then succeeds.
    """

    lock = _ModelGlobalStateLock()
    monkeypatch.setattr(_model_global_state, "_MODEL_GLOBAL_STATE_LOCK", lock)

    trace_started = threading.Event()
    release_trace = threading.Event()

    def traced_body(value):
        trace_started.set()
        assert release_trace.wait(timeout=60), "the test never released the trace"
        return value + 1

    from torch._dynamo.backends.registry import lookup_backend

    eager_backend = lookup_backend("eager")

    def backend(graph_module, example_inputs):
        # A real fx trace installs the process-wide nn.Module patch and stays
        # inside it until the test releases it.
        torch.fx.Tracer().trace(traced_body)
        return eager_backend(graph_module, example_inputs)

    compiled = torch_compile(_double, backend=backend)
    errors = []

    def compile_call():
        try:
            compiled(torch.ones(2))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(("compile", exc))

    compile_thread = threading.Thread(target=compile_call, daemon=True)
    compile_thread.start()
    assert trace_started.wait(timeout=60), "the lazy trace never started"

    ids = torch.tensor([[1, 2, 3, 4]])
    results = []

    def eager_call(entry):
        try:
            results.append(entry(input_ids=ids).logits.shape)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(("eager", exc))

    # Both the explicit ``forward`` and the ``model(...)`` entry (the patched
    # ``nn.Module.__call__``) must stay out of the trace window.
    eager_threads = [
        threading.Thread(target=eager_call, args=(entry,), daemon=True)
        for entry in (tiny_model.forward, tiny_model)
    ]
    for thread in eager_threads:
        thread.start()
    try:
        # The trace is parked, so the eager forward either raises (pre-fix) or
        # waits on the writer (post-fix). Give it time to do either.
        time.sleep(0.3)
        assert not errors, (
            "the eager forward failed while another thread's fx trace was "
            f"active: {errors!r}"
        )
        assert all(thread.is_alive() for thread in eager_threads), (
            "an eager forward did not wait for the compile writer"
        )
    finally:
        release_trace.set()
        compile_thread.join(timeout=60)
        for thread in eager_threads:
            thread.join(timeout=60)

    assert not errors, f"a call failed: {errors!r}"
    assert not compile_thread.is_alive()
    assert all(not thread.is_alive() for thread in eager_threads)
    assert results == [torch.Size([1, 4, 32]), torch.Size([1, 4, 32])]


def test_single_threaded_generate_still_works_and_compiles(tiny_model):
    """Generate with the compile path supported by this interpreter."""

    modules = find_modules(tiny_model.model, layers=[TorchLinear])
    assert modules, "the tiny checkpoint has no TorchLinear module"
    free_threading_build = is_free_threading_build()
    ids = torch.tensor([[1, 2, 3, 4]])
    generation_args = {"input_ids": ids, "max_new_tokens": 4, "do_sample": False}
    if free_threading_build:
        eager = tiny_model.generate(**generation_args)
        tiny_model.optimize(backend="eager")
        assert tiny_model.compiled

    assert all(
        isinstance(module.dequantize_weight, _CompiledDequantizeWeight) is (not free_threading_build)
        for module in modules.values()
    )

    frames_before = dynamo_traced_frames()
    output = tiny_model.generate(**generation_args)
    frames_after = dynamo_traced_frames()

    assert output.shape == (1, 8)
    assert frames_after > frames_before, "generate() did not trace/compile"
    if free_threading_build:
        torch.testing.assert_close(output, eager)
