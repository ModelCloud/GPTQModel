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
from ..nn_modules.qlinear.quik import QUIKLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.quik import QUIK
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()


class QuikProcessor(GPTQProcessor):
    """Captures calibrated activations and packs QUIK mixed-precision layers."""

    task_cls = QUIK
    linear_cls = QUIKLinear
    method = METHOD.QUIK
    format = FORMAT.QUIK

    calibration_dataset_owner = "QuikProcessor"

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("QuikProcessor's calibration_dataset cannot be modified")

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
        result.kept_weight = move_to(result.kept_weight, device=CPU)
        result.perm = move_to(result.perm, device=CPU)
        result.inv_perm = move_to(result.inv_perm, device=CPU)
        result.rows_sum = move_to(result.rows_sum, device=CPU)
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        if isinstance(module.module, Conv1D):
            return weight.t()
        return weight

    @staticmethod
    def _w_minus_wq_fp32(weight: torch.Tensor, replay_wq: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` plane without widening both operands.

        ``copy_`` and ``sub_`` convert the narrow operands directly into the
        result plane, so the elementwise result matches
        ``weight.float() - replay_wq.float()`` bitwise without allocating two
        additional full-size FP32 planes.
        """

        diff = torch.empty(weight.shape, dtype=torch.float32, device=weight.device)
        diff.copy_(weight)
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
            w_wq_diff = self._w_minus_wq_fp32(module.weight.data, replay_wq)
        else:
            w_wq_diff = None
        # The replay weight replaces the dense source weight immediately. The
        # old source is not needed after the EoRA difference above.
        module.weight.data = replay_wq

        result = self._result_to_cpu(result)

        with self.lock:
            module.state["quik_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                # EoRA consumes the reconstructed weight before finalization.
                # Reuse the live replay storage instead of copying the full
                # weight to host and back during the EoRA pass.
                module.state["wq"] = replay_wq.detach()

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp=f"{result.stats.get('damp', 0.0):.5f}",
            duration=duration,
        )

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        with self.lock:
            module.state.pop("w", None)
            module.state.pop("w_wq_diff", None)
            result = module.state.pop("quik_result")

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
                f"QuikProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], quik_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.QUIK
        model.quantize_config.format = FORMAT.QUIK
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "quik"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["QuikProcessor"]
