# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 calibration/quantization processor.

The processor owns the per-layer lifecycle only: Hessian capture is delegated
to :class:`gptqmodel.quantization.nvfp4.NVFP4Task`, the solve to the NVFP4
quantizer, and the packed storage to
:class:`gptqmodel.nn_modules.qlinear.nvfp4.NVFP4Linear`.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, Optional, Tuple

import torch
from torch.nn import Module

from gptqmodel_torch.conv1d import is_conv1d

from ..looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..looper.shared_input import SharedInputCaptureProcessor
from ..models import BaseQModel
from ..models._const import CPU
from ..nn_modules.qlinear.nvfp4 import NVFP4Linear
from ..quantization.config import METHOD
from ..quantization.gptq import SharedHessianFactorCache
from ..quantization.nvfp4 import NVFP4PackedWeights, NVFP4Task
from ..utils.backend import BACKEND
from ..utils.fallback import normalize_fallback
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to


log = setup_logger()

_DIFF_CHUNK_ELEMENTS = 1 << 22
_REPLAY_CHUNK_ELEMENTS = 2 << 20


class NVFP4Processor(SharedInputCaptureProcessor):
    """Captures Hessians and quantizes Linear modules to NVFP4."""

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            all_modules_in_single_pass=True,
            subset_early_stop=True,
        ),
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.PRIMARY,
    )

    def __init__(
        self,
        tokenizer,
        qcfg,
        calibration,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
        backend: BACKEND = BACKEND.NVFP4_TORCH,
    ):
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )
        self._init_shared_input_capture()
        self.calculate_w_wq_diff = calculate_w_wq_diff
        self.avg_losses = []
        if backend != BACKEND.NVFP4_TORCH:
            raise ValueError(
                f"NVFP4 requires the portable Torch pack backend, got {backend!r}."
            )
        self.pack_backend = backend

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("NVFP4Processor's calibration_dataset cannot be modified")

    def _shared_input_task_adopt(self, follower: NVFP4Task, leader: NVFP4Task) -> None:
        follower.adopt_hessian_from(leader)
        cache = leader._shared_hessian_cache
        if cache is None:
            cache = SharedHessianFactorCache(self._shared_input_capture_generation, leader.name)
            leader._shared_hessian_cache = cache
        follower._shared_hessian_cache = cache

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)

        qcfg_clone = copy.deepcopy(self.qcfg)
        overrides = resolved_cfg.overrides
        for key, value in overrides.items():
            setattr(qcfg_clone, key, value)
        if overrides:
            qcfg_clone.__post_init__()
        task = NVFP4Task(module=module, qcfg=qcfg_clone)
        task.fallback = normalize_fallback(
            resolved_cfg.get("fallback", None),
            normalize_fallback(fallback, self.qcfg.fallback),
        )
        task.expected_nsamples = getattr(self, "total_calibration_tokens", None)
        self.tasks[module.name] = task

    def is_skipped(self, module: NamedModule) -> bool:
        return self.tasks.get(module.name, False) == False  # noqa: E712

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        if self.shared_input_leader(name) is not None:
            def skip(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                """Follower of a shared-input group: the leader collects this Hessian."""

                del inp, out

            return skip

        def hook(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            self.tasks[name].add_batch(self.calibration_rows(inp[0].data), out.data)

        return hook

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        replay = weight.to(dtype=module.weight.dtype, device=module.weight.device)
        if is_conv1d(module.module):
            return replay.T.contiguous()
        return replay

    @staticmethod
    def _w_wq_diff(weight: torch.Tensor, replay_weight: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` difference with bounded row staging."""

        if weight.ndim != 2 or tuple(weight.shape) != tuple(replay_weight.shape):
            return weight.to(dtype=torch.float32) - replay_weight.to(dtype=torch.float32)
        rows, columns = int(weight.shape[0]), int(weight.shape[1])
        diff = torch.empty(
            (rows, columns), dtype=torch.float32, device=weight.device
        )
        if rows == 0 or columns == 0:
            return diff
        rows_per_chunk = max(1, _DIFF_CHUNK_ELEMENTS // columns)
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            chunk = diff[start:stop]
            chunk.copy_(weight[start:stop])
            chunk.sub_(replay_weight[start:stop])
        return diff

    @classmethod
    def _stage_replay_weight(
        cls,
        module: NamedModule,
        weight: torch.Tensor,
        *,
        need_diff: bool,
    ):
        """Cast and lay out ``weight`` into the module's replay storage.

        The module weight already owns storage in the target dtype and layout.
        Overwriting it in bounded row chunks avoids a second full-size replay
        plane beside the solver's FP32 reconstruction; the EoRA difference is
        accumulated from the old values in the same pass.
        """

        conv1d = is_conv1d(module.module)
        current = module.weight.data
        desired_dtype = current.dtype
        expected_shape = (
            (weight.shape[1], weight.shape[0])
            if conv1d and weight.ndim == 2
            else tuple(weight.shape)
        )
        reusable = (
            weight.ndim == 2
            and current.device == weight.device
            and tuple(current.shape) == expected_shape
            and current.is_contiguous()
        )
        if not reusable:
            replay = cls._replay_weight(module, weight)
            diff = cls._w_wq_diff(current, replay) if need_diff else None
            return replay, diff
        if not conv1d and weight.dtype == desired_dtype and weight.is_contiguous():
            diff = cls._w_wq_diff(current, weight) if need_diff else None
            return weight, diff

        diff = (
            torch.empty(current.shape, dtype=torch.float32, device=current.device)
            if need_diff
            else None
        )
        rows, columns = int(weight.shape[0]), int(weight.shape[1])
        rows_per_chunk = max(1, _REPLAY_CHUNK_ELEMENTS // max(1, columns))
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            source = weight[start:stop]
            target = source if source.dtype == desired_dtype else source.to(dtype=desired_dtype)
            if diff is not None:
                if conv1d:
                    destination = diff[:, start:stop]
                    destination.copy_(current[:, start:stop])
                    destination.sub_(target.t())
                else:
                    destination = diff[start:stop]
                    destination.copy_(current[start:stop])
                    destination.sub_(target)
            if conv1d:
                current[:, start:stop].copy_(target.t())
            else:
                current[start:stop].copy_(target)
            del target
        return current, diff

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        del device, subset, previous_subset, subset_index, subset_total

        self.draw_progress(f"Quantizing {module.name} in layer")

        task = self.tasks[module.name]
        try:
            result, duration, avg_loss = task.quantize()
            nsamples = task.nsamples
        finally:
            task.free()

        replay_weight, w_wq_diff = self._stage_replay_weight(
            module, result.weight, need_diff=self.calculate_w_wq_diff
        )
        if not self.calculate_w_wq_diff:
            w_wq_diff = None

        packed_weight = result.packed
        scale_codes = result.scale_codes
        global_scale = result.global_scale
        # Release the solver's FP32 reconstruction plane before moving the
        # packed payload to host.
        del result
        packed = NVFP4PackedWeights(
            packed=move_to(packed_weight, device=CPU),
            scale_codes=move_to(scale_codes, device=CPU),
            global_scale=move_to(global_scale, device=CPU),
        )
        del packed_weight, scale_codes, global_scale
        with self.lock:
            module.state["nvfp4_result"] = packed
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                # EoRA consumes this tensor before the layer leaves the device
                # and moves its final copy to CPU itself.  Keep the replay
                # tensor's storage instead of materializing a second full CPU
                # weight while the device replay copy is still live.
                module.state["wq"] = replay_weight.detach()

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp=f"{float(task.qcfg.damp_percent):.5f}",
            duration=duration,
        )
        module.weight.data = replay_weight

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs

        with self.lock:
            module.state.pop("w", None)
            module.state.pop("w_wq_diff", None)
            wq = module.state.pop("wq") if self.calculate_w_wq_diff else None
            result = module.state.pop("nvfp4_result")
        if self.calculate_w_wq_diff:
            # Release the EoRA difference before materializing the CPU weight.
            module.weight.data = wq.to(CPU)
            del wq
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        qmodule = self.build_quant_module(
            module,
            model,
            NVFP4Linear,
            format=self.qcfg.format,
            backend=BACKEND.NVFP4_TORCH,
            init_kwargs=self.qcfg.quant_linear_init_kwargs(),
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"NVFP4Processor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )

        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], nvfp4_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model.quantize_config.method = METHOD.NVFP4
        model.quantize_config.format = model.quantize_config.checkpoint_format_for_settings()
        super().finalize(model=model, **kwargs)

    calibration_dataset_owner = "NVFP4Processor"

    @classmethod
    def name(cls) -> str:
        return "nvfp4"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["NVFP4Processor"]
