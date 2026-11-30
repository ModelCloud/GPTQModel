# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Track the layer a quantization run is currently staging.

Both loopers move a layer to the quantization device before they touch it
(``BaseQModel.pre_quantize`` and the per-module weight-only prepare step), and
the success path relies on ``post_quantize`` to move it back. A
``StopMainLoop``/exception/Ctrl-C unwinds before that step, so the failure
cleanup needs to know which layer is mid-stage and where it came from. Without
it the in-flight layer keeps accelerator tensors while the rest of the model is
back on CPU, and every later forward raises a device-mismatch error (#4546,
#5011).

The tracker also owns the looper-side exit steps both loopers hand to
``RunExitRecovery`` (fence, restore, materialize, release). Each looper
supplies ``_run_processors()`` and overrides the class attributes below for
its log wording and release order.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from .. import DEVICE_THREAD_POOL
from ..models._const import CPU
from ..utils.device import get_device
from ..utils.logger import setup_logger
from ..utils.looper_helpers import rehome_module_to_device
from ..utils.offload import (
    bind_private_offload_root,
    ensure_version_counters,
    has_disk_offloaded_modules,
    materialize_remaining_meta_modules,
    release_private_offload_root,
    restore_disk_offloaded_modules,
    restore_offloaded_modules,
)
from .loop_processor import rehome_failed_run_kernels, release_failed_run_processors
from .run_exit_recovery import RunExitRecovery


log = setup_logger()


class InflightLayerTracker:
    """Remember the staged layer and its pre-run home device."""

    # Class-level default so a looper that never stages a layer needs no
    # initialization hook and cleanup stays a no-op.
    _inflight_layer: Optional[Tuple[torch.nn.Module, torch.device]] = None
    #: Run name in the fence's drain warning.
    _fence_run_label = "quantization run"
    #: Run name in the debug line that keeps a disk-offloaded run's root.
    _kept_root_run_label = "run"
    #: Release processor handles before restoring the model (``RunExitRecovery``).
    _release_processors_before_restore = True

    def _track_inflight_layer(
        self,
        module: torch.nn.Module,
        home_device: Optional[torch.device] = None,
    ) -> None:
        """Remember the layer being staged and its pre-run home device."""

        if not isinstance(module, torch.nn.Module):
            return
        if home_device is None:
            try:
                home_device = get_device(module)
            except Exception:
                home_device = CPU
        # A lazy shell has no usable runtime placement to return to, so the
        # model's ordinary CPU home is the only safe destination.
        if getattr(home_device, "type", None) == "meta":
            home_device = CPU
        self._inflight_layer = (module, home_device)

    def _clear_inflight_layer(self) -> None:
        """Mark the current layer as complete so failure cleanup ignores it."""

        self._inflight_layer = None

    def _restore_inflight_layer(self) -> None:
        """Return a cancelled/failed in-flight layer to its pre-run device.

        The stage moves the whole layer to the compute device before a subset
        forward. The success path relies on ``post_quantize`` to move it back,
        but a ``StopMainLoop``/exception unwinds before that step, leaving every
        parameter and buffer of the layer on the accelerator (issue #4546).

        A cancelled subset can also unwind while its capture hooks are still
        installed, and the failure path never reached the stage's release. The
        inline ``forward_hook``/``forward_hook_last`` pair would then make every
        later forward raise ``StopForward`` (issue #5009), so clear it here as a
        safety net for the windows the stage guard cannot see.
        """

        inflight = self._inflight_layer
        self._inflight_layer = None
        if inflight is None:
            return
        module, home_device = inflight
        self._clear_layer_capture_hooks(module)
        self._unwrap_hooked_linears(module)
        try:
            rehome_module_to_device(
                module,
                home_device,
                move_parameters=True,
                move_buffers=True,
                root_module=getattr(self.gptq_model, "model", None),
            )
        except Exception:
            # Cleanup must never mask the cancellation/failure that got us
            # here; ``rehome_module_to_device`` already reports per-tensor
            # failures, so this only guards unexpected structural errors.
            log.warning(
                "failed to restore in-flight quantization layer to %s",
                home_device,
                exc_info=True,
            )

    def _unwrap_failed_run_hooked_linears(self) -> None:
        """Return every float projection of a failed run to a plain linear.

        A cancelled run can be interrupted anywhere in finalization, and the
        looper clears its in-flight tracker as soon as the layer's last
        processor returns -- before the asynchronous packers drain. Recovery
        therefore sweeps the whole finished model rather than only the tracked
        layer. Quantized kernels are not ``HookedLinear``, so completed layers
        are unaffected (issue #5089).
        """

        model = getattr(self.gptq_model, "model", None)
        if model is None:
            return
        self._unwrap_hooked_linears(model)

    @staticmethod
    def _unwrap_hooked_linears(module: torch.nn.Module) -> None:
        """Return the in-flight layer's float projections to plain linears.

        A cancelled layer can hold both packed modules and float modules that
        were staged for capture. ``HookedLinear.forward`` always runs in
        inference mode, so a default grad-mode forward through a layer that
        mixes its inference-mode outputs with a packed sibling's ordinary
        outputs raises "Inference tensors cannot be saved for backward". That
        is exactly the partially quantized layer a cancelled run leaves behind,
        and the cancelled-run contract promises a plain forward works.
        """

        from ..nn_modules.hooked_linear import unwrap_hooked_linears

        try:
            unwrap_hooked_linears(module)
        except Exception:
            # Cleanup must never mask the cancellation/failure that got us
            # here; the wrapper is only a capture convenience on a dead run.
            log.warning(
                "failed to restore the in-flight layer's float projections",
                exc_info=True,
            )

    @staticmethod
    def _clear_layer_capture_hooks(module: torch.nn.Module) -> None:
        """Drop capture hooks a cancelled subset stage did not release (#5009)."""

        for submodule in module.modules():
            if getattr(submodule, "forward_hook", None) is not None:
                submodule.forward_hook = None
            if getattr(submodule, "forward_hook_last", False):
                submodule.forward_hook_last = False

    def _bind_private_offload_namespace(self) -> None:
        """Give this run a private offload root under the configured path."""

        config = getattr(self.gptq_model, "quantize_config", None)
        if config is None:
            return
        run_root = bind_private_offload_root(self.gptq_model)
        if run_root is None:
            return
        private_config = self.gptq_model.quantize_config
        # Processors are built before the looper and may hold the shared config
        # object; point them at the private copy so every offload write during
        # this run lands in the same namespace the model saves from.
        for processor in self._run_processors():
            if getattr(processor, "qcfg", None) is config:
                processor.qcfg = private_config

    def _restore_offloaded_base_modules(self, *, strict: bool) -> None:
        entries = getattr(self, "_offloaded_base_modules", None)
        if not entries:
            return
        self._offloaded_base_modules = []
        restore_offloaded_modules(self.gptq_model.model, entries, strict=strict)

    def _restore_disk_offloaded_modules(self) -> None:
        """Bring the disk-offloaded quantized modules back into memory.

        Offload bounds host memory while the loop runs. Once it returns, the
        in-session model must not depend on the run's bundles (issue #4450).
        """

        restore_disk_offloaded_modules(self.gptq_model.model, device=CPU, strict=True)

    def _materialize_remaining_meta_modules(self) -> None:
        """Load modules the lazy shell left on meta (e.g. an untied lm_head)."""

        materialize_remaining_meta_modules(self.gptq_model, device=CPU)

    def _materialize_meta_modules(self, *, strict: bool) -> None:
        """Fill every module the lazy shell still holds on meta; ``strict`` is for overrides."""

        self._materialize_remaining_meta_modules()

    def _materialize_unreached_meta_modules(self) -> None:
        """Best-effort fill of the layers a cancelled/failed run never reached.

        With the default ``offload_to_disk=True`` the model is a lazy meta
        shell: the loop materializes each layer on demand, so every layer after
        the cancel point still owns meta tensors and has no offload hook. The
        success path fills those modules in ``_materialize_remaining_meta_
        modules``; the failure path must do the same or the next forward fails
        on the first unreached layer (#4860). Cleanup must never mask the
        cancellation that got us here, so a materialization failure is logged
        and ignored.
        """

        try:
            self._materialize_meta_modules(strict=False)
        except Exception:
            log.warning(
                "failed to materialize the layers the cancelled/failed run never reached",
                exc_info=True,
            )

    def _release_run_workspace(self) -> None:
        """Release processor-owned scratch shared across the whole run."""

        for processor in self._run_processors():
            processor.release_run_workspace()

    def _release_failed_run_processors(self) -> None:
        """Close the per-run resources a successful loop releases in ``finalize``.

        A cancelled or failed run never reaches ``finalize()``, which is the only
        other place a processor closes its Device-SMI handles. Without this every
        attempt leaves one daemon sampler thread per device (and CPU) polling for
        the life of the process (#4813). Each release is independent and must
        never mask the failure that got us here.
        """

        release_failed_run_processors(self._run_processors())

    def _fence_run_work(self, *extra_waits: Tuple[str, Callable[[], None]]) -> None:
        """Wait for work this run already submitted before tearing its state down.

        ``loop()`` drains the device pool and the watcher threads only on the
        success path. The failure path used to restore the model and delete the
        per-run offload directory while already-submitted submodule finalizers
        were still executing: those finalizers re-created the run directory
        that ``release_private_offload_root`` had just removed (leaking one
        layer's bundles per failed run) and kept packing/replacing modules
        after ``quantize()`` had already raised (issue #4595).

        ``extra_waits`` run between the device and stream pools. Each wait is
        independent. A pool that fails to drain must not skip the remaining
        waits, and nothing here may mask the original exception.
        """

        from ..utils.stream import STREAM_DEVICE_POOL

        waits = (
            ("device thread pool", DEVICE_THREAD_POOL.wait),
            *extra_waits,
            ("stream device pool", STREAM_DEVICE_POOL.wait),
        )
        for label, wait in waits:
            try:
                wait()
            except Exception:
                log.warning(
                    f"failed to drain the %s while failing the {self._fence_run_label}",
                    label,
                    exc_info=True,
                )

    def _release_or_keep_private_offload_root(self) -> None:
        """Keep the per-run root while a disk-offloaded shell still reads it."""

        model = getattr(self.gptq_model, "model", None)
        if model is not None and has_disk_offloaded_modules(model):
            log.debug(
                "Offload: keeping the per-run directory for the disk-offloaded "
                f"layers of a cancelled/failed {self._kept_root_run_label}."
            )
        else:
            release_private_offload_root(self.gptq_model)

    def _make_run_exit_recovery(self, **steps) -> RunExitRecovery:
        """Build the one run-scoped owner of this run's exit obligations.

        ``steps`` adds or replaces the looper-specific ``RunExitRecovery``
        arguments on top of the steps both loopers share.
        """

        return RunExitRecovery(
            **{
                "fence": self._fence_run_work,
                "release_processors": self._release_failed_run_processors,
                "restore_inflight": self._restore_inflight_layer,
                "unwrap_hooked": self._unwrap_failed_run_hooked_linears,
                "restore_offloaded": self._restore_offloaded_base_modules,
                "materialize_unreached": self._materialize_unreached_meta_modules,
                "rehome_kernels": lambda: rehome_failed_run_kernels(self.gptq_model),
                "repair_counters": lambda: ensure_version_counters(self.gptq_model.model),
                "release_private_root": self._release_or_keep_private_offload_root,
                "restore_disk": self._restore_disk_offloaded_modules,
                "materialize_success": lambda: self._materialize_meta_modules(strict=True),
                "release_workspace": self._release_run_workspace,
                "release_processors_before_restore": self._release_processors_before_restore,
                **steps,
            }
        )


__all__ = ["InflightLayerTracker"]
