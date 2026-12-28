# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.conv1d import Conv1D

from ..looper.checkpoint_modules import is_packed_module
from ..looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from ..looper.loop_processor import bind_resolved_module_config
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.kronq import KronQLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.kronq import KronQ
from ..utils.backend import BACKEND
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()


class KronQProcessor(GPTQProcessor):
    """Captures calibrated activations and packs KronQ BiIP payloads."""

    task_cls = KronQ
    linear_cls = KronQLinear
    method = METHOD.KRONQ
    format = FORMAT.KRONQ
    supports_attention_sink_weight = False

    calibration_dataset_owner = "KronQProcessor"

    def __init__(
        self,
        tokenizer,
        qcfg,
        calibration,
        forward=None,
        calculate_w_wq_diff: bool = False,
        *,
        kronq_gradients: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
            calculate_w_wq_diff=calculate_w_wq_diff,
        )
        self.kronq_gradients = {} if kronq_gradients is None else dict(kronq_gradients)

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("KronQProcessor's calibration_dataset cannot be modified")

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
        gradient_cov = self.kronq_gradients.pop(module.full_name, None)
        if gradient_cov is None and str(qcfg_clone.rotation) == "hadamard":
            raise RuntimeError(
                f"KronQ: missing precomputed output-gradient diagonal for `{module.full_name}`."
            )
        task = self.task_cls(
            module=module,
            qcfg=qcfg_clone,
            gradient_cov=gradient_cov,
        )
        task.fallback = qcfg_clone.fallback
        task.expected_nsamples = getattr(self, "total_calibration_tokens", None)
        self.tasks[module.name] = task

    def _shared_input_task_enabled(self, task: Any) -> bool:
        return False

    def _shared_input_task_signature(self, task: Any) -> Optional[tuple]:
        return None

    @staticmethod
    def _result_to_cpu(result):
        result.codes = move_to(result.codes, device=CPU)
        result.scale = move_to(result.scale, device=CPU)
        result.zero = move_to(result.zero, device=CPU)
        if result.gid is not None:
            result.gid = move_to(result.gid, device=CPU)
        result.input_mul = move_to(result.input_mul, device=CPU)
        result.output_mul = move_to(result.output_mul, device=CPU)
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        if isinstance(module.module, Conv1D):
            return weight.t()
        return weight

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
            w_wq_diff = (
                module.weight.data.to(dtype=torch.float32)
                - replay_wq.to(dtype=torch.float32)
            )
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)

        with self.lock:
            module.state["kronq_result"] = result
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
            result = module.state.pop("kronq_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = getattr(kernel, "SUPPORTS_BACKENDS", [BACKEND.KRONQ_TORCH])[0]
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
                f"KronQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], kronq_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.KRONQ
        model.quantize_config.format = FORMAT.KRONQ
        self.kronq_gradients.clear()
        # Skip GPTQProcessor.finalize, which rewrites the method to GPTQ.
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "kronq"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["KronQProcessor"]
