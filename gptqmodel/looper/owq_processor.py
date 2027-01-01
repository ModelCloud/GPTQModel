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
from ..nn_modules.qlinear.owq import OWQLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.owq import OWQ
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()

_OWQ_DIFF_CHUNK_VALUES = 1 << 20


class OWQProcessor(GPTQProcessor):
    """Captures calibrated activations and packs OWQ mixed-precision layers.

    Activation capture, calibration masks, attention-sink weighting and MoE
    row handling are shared with the GPTQ processor; OWQ replaces task
    construction, the solver stage, packing and finalization.
    """

    task_cls = OWQ
    linear_cls = OWQLinear
    method = METHOD.OWQ
    format = FORMAT.OWQ

    calibration_dataset_owner = "OWQProcessor"

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("OWQProcessor's calibration_dataset cannot be modified")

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
        result.codes = move_to(result.codes, device=CPU)
        result.scales = move_to(result.scales, device=CPU)
        result.zeros = move_to(result.zeros, device=CPU)
        result.weak_indices = move_to(result.weak_indices, device=CPU)
        result.weak_weight = move_to(result.weak_weight, device=CPU)
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        if isinstance(module.module, Conv1D):
            return weight.t()
        return weight

    @staticmethod
    def _w_wq_diff(weight: torch.Tensor, replay_wq: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` difference with bounded row staging."""

        if weight.dtype == torch.float32 and replay_wq.dtype == torch.float32:
            return weight - replay_wq
        rows, columns = int(weight.shape[0]), int(weight.shape[1])
        diff = torch.empty((rows, columns), dtype=torch.float32, device=weight.device)
        rows_per_chunk = max(1, _OWQ_DIFF_CHUNK_VALUES // max(1, columns))
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            chunk = diff[start:stop]
            chunk.copy_(weight[start:stop])
            replay_chunk = replay_wq[start:stop]
            if replay_chunk.dtype != torch.float32:
                replay_chunk = replay_chunk.to(dtype=torch.float32)
            chunk.sub_(replay_chunk)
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
            module.state["owq_result"] = result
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
            result = module.state.pop("owq_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = kernel.CONSTRAINTS.backends[0]
        init_kwargs = dict(self.qcfg.quant_linear_init_kwargs())
        init_kwargs["weak_columns"] = int(result.weak_columns)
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
                f"OWQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], owq_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.OWQ
        model.quantize_config.format = FORMAT.OWQ
        # Skip GPTQProcessor.finalize, which rewrites the method to GPTQ.
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "owq"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["OWQProcessor"]
