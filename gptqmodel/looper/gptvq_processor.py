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
from ..nn_modules.qlinear.gptvq import GPTVQLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.gptvq import GPTVQ
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()


class GPTVQProcessor(GPTQProcessor):
    """Captures calibrated activations and packs GPTVQ 2D codebook groups.

    Activation capture, calibration masks, attention-sink weighting and MoE
    row handling are shared with the GPTQ processor; GPTVQ replaces only
    task construction, the solver stage, packing and finalization.
    """

    task_cls = GPTVQ
    linear_cls = GPTVQLinear
    method = METHOD.GPTVQ
    format = FORMAT.GPTVQ

    calibration_dataset_owner = "GPTVQProcessor"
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
        raise NotImplementedError("GPTVQProcessor's calibration_dataset cannot be modified")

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
        result.indices = move_to(result.indices, device=CPU)
        result.codebook = move_to(result.codebook, device=CPU)
        result.codebook_scale = move_to(result.codebook_scale, device=CPU)
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        if isinstance(module.module, Conv1D):
            return weight.t()
        return weight

    @staticmethod
    def _w_wq_diff(weight: torch.Tensor, replay_wq: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` difference in one owned plane."""
        # ``to`` is a no-op for an FP32 input, so ask for an owned copy before
        # the in-place subtraction; otherwise the module weight is mutated.
        diff = weight.to(dtype=torch.float32, copy=True)
        diff.sub_(replay_wq)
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
        if self.calculate_w_wq_diff:
            w_wq_diff = self._w_wq_diff(module.weight.data, replay_wq)
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)

        with self.lock:
            module.state["gptvq_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                # EoRA consumes the replay tensor before the layer leaves the
                # device and moves its final copy to CPU itself. Keep the
                # replay storage instead of materializing a second full CPU
                # weight while the device copy is still live. When EoRA is not
                # requested, submodule_finalize pops this entry and moves the
                # replay tensor to CPU before packing.
                module.state["wq"] = replay_wq.detach()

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
        with self.lock:
            module.state.pop("w", None)
            module.state.pop("w_wq_diff", None)
            wq = module.state.pop("wq") if self.calculate_w_wq_diff else None

        if self.calculate_w_wq_diff:
            # Release the EoRA difference before materializing the CPU weight.
            module.weight.data = wq.to(CPU)
            del wq
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        with self.lock:
            result = module.state.pop("gptvq_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = kernel.CONSTRAINTS.backends[0]
        qmodule = self.build_quant_module(
            module,
            model,
            kernel,
            backend=backend,
            init_kwargs=self.qcfg.quant_linear_init_kwargs(),
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"GPTVQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], gptvq_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        model.quantize_config.method = METHOD.GPTVQ
        model.quantize_config.format = FORMAT.GPTVQ
        # Skip GPTQProcessor.finalize, which rewrites the method to GPTQ.
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "gptvq"

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and getattr(task, "fwd_counter", 0) > 0)


__all__ = ["GPTVQProcessor"]
