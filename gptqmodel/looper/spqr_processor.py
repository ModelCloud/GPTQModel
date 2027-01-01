# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.conv1d import Conv1D

from ..looper.checkpoint_modules import is_packed_module
from ..looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from ..looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.spqr import SpQRLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.spqr import SpQR
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()


class SpQRProcessor(GPTQProcessor):
    """Capture activations and pack SpQR two-level sparse projections."""

    task_cls = SpQR
    linear_cls = SpQRLinear
    method = METHOD.SPQR
    format = FORMAT.SPQR

    calibration_dataset_owner = "SpQRProcessor"
    checkpoint_subset_boundaries = False

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
        ),
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.UNSUPPORTED,
    )

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("SpQRProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        qcfg_clone = clone_gptq_config_for_module(
            self.qcfg,
            module.full_name,
            fallback=fallback,
            resolved_cfg=resolved_cfg,
        )
        if qcfg_clone is None:
            return
        bind_resolved_module_config(module, resolved_cfg)
        self.qcfg_dynamic = qcfg_clone
        task = self.task_cls(module=module, qcfg=qcfg_clone)
        task.fallback = qcfg_clone.fallback
        task.expected_nsamples = getattr(self, "total_calibration_tokens", None)
        self.tasks[module.name] = task

    def _shared_input_task_enabled(self, task: Any) -> bool:
        return False

    def _shared_input_task_signature(self, task: Any) -> Optional[tuple]:
        return None

    @staticmethod
    def _result_to_cpu(result):
        for name in (
            "qweight",
            "group_codes",
            "ss",
            "zs",
            "sz",
            "zz",
            "rows",
            "cols",
            "vals",
        ):
            setattr(result, name, move_to(getattr(result, name), device=CPU))
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        target_dtype = getattr(module, "module_dtype", None)
        if target_dtype is not None and weight.dtype != target_dtype:
            weight = weight.to(dtype=target_dtype)
            if not bool(weight.isfinite().all()):
                raise ValueError(f"SpQR decoded weights overflow the source dtype {target_dtype}.")
        if isinstance(module.module, Conv1D):
            return weight.t().contiguous()
        return weight.contiguous()

    @staticmethod
    def _weight_diff_fp32(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Build ``source - target`` in FP32 without two full cast planes.

        The source and target weights share the module's storage layout.  The
        FP32 source plane is the result buffer; each target row chunk is cast
        and subtracted in place, so only one bounded chunk is transient.
        """

        if source.shape != target.shape:
            raise ValueError(
                f"SpQRProcessor: weight shapes differ: {tuple(source.shape)} vs {tuple(target.shape)}."
            )
        diff = source.detach().to(dtype=torch.float32, copy=True)
        if diff.ndim == 0:
            return diff.sub_(target.detach().to(dtype=torch.float32))
        rows = int(diff.shape[0])
        row_elements = max(1, int(diff.numel()) // max(1, rows))
        rows_per_chunk = max(1, (1 << 22) // row_elements)
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            chunk = target.detach()[start:stop].to(dtype=torch.float32)
            diff[start:stop].sub_(chunk)
            del chunk
        return diff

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

        replay_wq = self._replay_weight(module, result.quantized_weight)
        # A Conv1D replay transposes into a new tensor; release the solver
        # plane before the optional FP32 diff allocation.  For a same-dtype
        # linear layer ``replay_wq`` is that tensor and keeps it alive.
        result.quantized_weight = None
        if self.calculate_w_wq_diff:
            w_wq_diff = self._weight_diff_fp32(module.weight.data, replay_wq)
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)
        with self.lock:
            module.state["spqr_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                module.state["wq"] = replay_wq.detach().to(device=CPU, copy=True)

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp=f"{result.stats.get('damp', 0.0):.5f}",
            duration=duration,
        )
        module.weight.data = replay_wq

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        with self.lock:
            module.state.pop("w", None)
            module.state.pop("w_wq_diff", None)
            result = module.state.pop("spqr_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = kernel.CONSTRAINTS.backends[0]
        init_kwargs = dict(self.qcfg.quant_linear_init_kwargs())
        init_kwargs["row_group_size"] = int(result.row_group_size)
        init_kwargs["layout_version"] = result.layout_version
        qmodule = self.build_quant_module(
            module,
            model,
            kernel,
            backend=backend,
            init_kwargs=init_kwargs,
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"SpQRProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], spqr_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.SPQR
        model.quantize_config.format = FORMAT.SPQR
        # Skip GPTQProcessor.finalize, which rewrites the method to GPTQ.
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "spqr"

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and getattr(task, "fwd_counter", 0) > 0)


__all__ = ["SpQRProcessor"]
