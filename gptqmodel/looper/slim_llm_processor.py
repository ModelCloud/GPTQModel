# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.layout import is_transformers_conv1d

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
from ..nn_modules.qlinear.slim_llm import SlimLLMLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.slim_llm import SlimLLM
from ..utils.backend import BACKEND
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()


class SlimLLMProcessor(GPTQProcessor):
    """Capture calibration rows and pack SliM-LLM mixed-precision projections."""

    task_cls = SlimLLM
    linear_cls = SlimLLMLinear
    method = METHOD.SLIM_LLM
    format = FORMAT.SLIM_LLM

    calibration_dataset_owner = "SlimLLMProcessor"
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
        raise NotImplementedError("SlimLLMProcessor's calibration_dataset cannot be modified")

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
        if not (isinstance(module.module, torch.nn.Linear) or is_transformers_conv1d(module.module)):
            raise NotImplementedError(
                f"SlimLLMProcessor supports linear and Conv1D projections only; "
                f"module `{module.full_name}` is {type(module.module).__name__}."
            )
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
        for name in ("codes", "group_bits", "scales", "zeros"):
            setattr(result, name, move_to(getattr(result, name), device=CPU))
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        target_dtype = getattr(module, "module_dtype", None)
        if target_dtype is not None and weight.dtype != target_dtype:
            weight = weight.to(dtype=target_dtype)
            if not bool(weight.isfinite().all()):
                raise ValueError(f"SliM-LLM decoded weights overflow the source dtype {target_dtype}.")
        if is_transformers_conv1d(module.module):
            return weight.t().contiguous()
        return weight.contiguous()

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
        # The replay weight now owns the values; release the solver's FP32
        # working plane before any optional difference plane is built.
        result.quantized_weight = None
        if self.calculate_w_wq_diff:
            w_wq_diff = module.weight.data.to(dtype=torch.float32) - replay_wq.to(dtype=torch.float32)
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)
        with self.lock:
            module.state["slim_result"] = result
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
            result = module.state.pop("slim_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = getattr(kernel, "SUPPORTS_BACKENDS", [BACKEND.SLIM_LLM_TORCH])[0]
        init_kwargs = dict(self.qcfg.quant_linear_init_kwargs())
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
                f"SlimLLMProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], slim_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        model.quantize_config.method = METHOD.SLIM_LLM
        model.quantize_config.format = FORMAT.SLIM_LLM
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "slim_llm"

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and getattr(task, "fwd_counter", 0) > 0)


__all__ = ["SlimLLMProcessor"]
