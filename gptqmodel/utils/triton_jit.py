# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel-owned ``triton.jit`` for the package's own kernels.

Triton's compiler uses nanobind objects that are not free-thread safe. Two
threads that miss the same kernel cache entry compile together and libtriton
aborts the process ("attempted to delete an unknown instance", exit 134) under
``PYTHON_GIL=0``. GPT-QModel kernels are therefore built with :func:`jit`,
which returns a :class:`JITFunction` subclass whose ``_do_compile`` takes one
process-wide lock and rechecks the kernel cache, collapsing concurrent misses
for a key into a single compile.

Triton itself is never modified: kernels from other libraries keep Triton's
stock ``JITFunction``.
"""

from __future__ import annotations

import functools
import threading


__all__ = ["direct_launch_ready", "jit", "launch_triton_cached"]


# Process-wide because the unsafe state lives inside libtriton, not per kernel.
_TRITON_COMPILE_LOCK = threading.RLock()


def _single_flight_triton_compile(self, key, device, compile_fn):
    """Compile ``key`` once, serializing every GPT-QModel libtriton compile."""

    try:
        kernel_cache = self.device_caches[device][0]
    except (AttributeError, KeyError, IndexError, TypeError):
        kernel_cache = None

    with _TRITON_COMPILE_LOCK:
        if kernel_cache is not None:
            cached = kernel_cache.get(key)
            if cached is not None:
                return cached
        return compile_fn()


@functools.lru_cache(maxsize=1)
def jit_function_class():
    """Return ``GPTQModelJITFunction`` (built lazily: Triton is optional)."""

    from triton.runtime.jit import JITFunction

    class GPTQModelJITFunction(JITFunction):
        """``JITFunction`` whose cold compiles are single-flight and serialized."""

        def _do_compile(self, key, *args, **kwargs):
            device = kwargs.get("device")
            if device is None and len(args) > 1:
                device = args[1]
            parent = super()._do_compile

            def compile_fn():
                return parent(key, *args, **kwargs)

            return _single_flight_triton_compile(self, key, device, compile_fn)

    GPTQModelJITFunction.__module__ = __name__
    GPTQModelJITFunction.__qualname__ = "GPTQModelJITFunction"
    return GPTQModelJITFunction


def _interpret_mode() -> bool:
    try:
        from triton import knobs
    except ImportError:  # Triton < 3.4 reads the environment directly
        import os

        return os.environ.get("TRITON_INTERPRET", "0").lower() in ("1", "true", "on", "yes")
    return bool(knobs.runtime.interpret)


def jit(fn=None, **kwargs):
    """Drop-in for ``triton.jit`` that builds a GPT-QModel-owned kernel object."""

    def decorator(func):
        if _interpret_mode():
            # The interpreter never reaches libtriton's compiler.
            import triton

            return triton.jit(func, **kwargs)
        return jit_function_class()(func, **kwargs)

    return decorator(fn) if fn is not None else decorator


def _launch_hook_active(hook: object) -> bool:
    """Whether a Triton launch hook would run callbacks."""

    if hook is None:
        return False
    calls = getattr(hook, "calls", None)
    if calls is None:
        return True
    return bool(calls)


_TRITON_RUNTIME = None
_TRITON_COMPILATION = None


def _triton_knobs_state():
    global _TRITON_RUNTIME, _TRITON_COMPILATION
    if _TRITON_RUNTIME is None:
        try:
            from triton import knobs
        except Exception:
            return None, None
        _TRITON_RUNTIME = getattr(knobs, "runtime", None)
        _TRITON_COMPILATION = getattr(knobs, "compilation", None)
    return _TRITON_RUNTIME, _TRITON_COMPILATION


def direct_launch_ready() -> bool:
    """Whether a cached Triton launcher may skip the per-call argument binder.

    Triton installs launch hooks for profilers and debug instrumentation.  Keep
    the standard runner active in those modes so the hook observes the launch.
    """

    runtime, compilation = _triton_knobs_state()
    if runtime is None or getattr(runtime, "debug", False):
        return False
    if _launch_hook_active(getattr(runtime, "launch_enter_hook", None)):
        return False
    if _launch_hook_active(getattr(runtime, "launch_exit_hook", None)):
        return False
    try:
        instrumentation = getattr(compilation, "instrumentation_mode", "")
    except Exception:
        instrumentation = ""
    return not instrumentation


_TRITON_GET_STREAM = None


def _init_triton_stream():
    global _TRITON_GET_STREAM
    if _TRITON_GET_STREAM is None:
        from triton.runtime import driver

        _TRITON_GET_STREAM = driver.active.get_current_stream
    return _TRITON_GET_STREAM


def launch_triton_cached(
    kernel,
    cache: dict,
    key: tuple,
    grid,
    args: tuple,
    num_warps: int | None = None,
    device_index: int | None = None,
    num_stages: int | None = None,
    max_cache: int = 64,
) -> None:
    """Launch ``kernel`` through a cached compiled launcher when safe.

    ``JITFunction.run`` re-binds every argument and rebuilds the specialization
    cache key on each call.  For decode-sized kernels that bookkeeping can cost
    more than the GPU work itself.  The first call per specialization compiles
    and caches the compiled launcher; later calls reuse it.  Profiler hooks and
    debug instrumentation always take the normal runner.  The stream is read
    per call, so stream switches and CUDA Graph capture stay correct.
    """

    import torch

    if device_index is None:
        device_index = torch.cuda.current_device()
    if not isinstance(grid, tuple):
        grid = (grid,)
    grid_0 = grid[0]
    grid_1 = grid[1] if len(grid) > 1 else 1
    grid_2 = grid[2] if len(grid) > 2 else 1
    direct = direct_launch_ready()
    entry = cache.get(key) if direct else None
    if entry is not None:
        run, function, packed_metadata = entry
        get_stream = _TRITON_GET_STREAM
        if get_stream is None:
            get_stream = _init_triton_stream()
        if torch.cuda.current_device() == device_index:
            stream = get_stream(device_index)
            run(
                grid_0, grid_1, grid_2, stream, function, packed_metadata,
                None, None, None, *args,
            )
        else:
            with torch.cuda.device(device_index):
                stream = get_stream(device_index)
                run(
                    grid_0, grid_1, grid_2, stream, function, packed_metadata,
                    None, None, None, *args,
                )
        return

    launch_kwargs = {}
    if num_warps is not None:
        launch_kwargs["num_warps"] = num_warps
    if num_stages is not None:
        launch_kwargs["num_stages"] = num_stages
    if torch.cuda.current_device() == device_index:
        compiled = kernel[grid](*args, **launch_kwargs)
    else:
        with torch.cuda.device(device_index):
            compiled = kernel[grid](*args, **launch_kwargs)

    if direct and len(cache) < max_cache:
        try:
            # ``CompiledKernel.run`` initialises its launcher lazily.
            run = compiled.run
            if not (
                getattr(run, "gsan_enabled", False)
                or getattr(run, "global_scratch_size", 0)
                or getattr(run, "profile_scratch_size", 0)
            ):
                cache[key] = (
                    run,
                    compiled.function,
                    compiled.packed_metadata,
                )
        except Exception:
            # A different Triton launcher layout keeps the normal runner.
            pass
