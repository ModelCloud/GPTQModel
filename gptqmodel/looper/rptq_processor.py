# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import MethodType
from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.conv1d import Conv1D

from ..looper.checkpoint_modules import is_packed_module
from ..looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from ..looper.loop_processor import bind_resolved_module_config
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.rptq import RPTQLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.rptq import RPTQ
from ..quantization.rptq_codec import quantize_dequantize_activations_dynamic
from ..utils.backend import BACKEND
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()



def _enable_activation_replay(module, result) -> None:
    """Fake-quantize activations during calibration replay for later layers.

    The layer's own activation grid was fitted from the captured inputs.  Later
    layers must observe those quantized outputs while their input ranges are
    being measured, otherwise the calibrated grids describe an unquantized
    activation distribution and saturate at inference time.
    """

    activation_bits = int(result.activation_bits)
    if activation_bits >= 16 or getattr(module, "_rptq_replay_enabled", False):
        return
    perm_cpu = result.perm.to(dtype=torch.int64)
    inv_perm_cpu = torch.argsort(perm_cpu, stable=True)
    bounds = [int(value) for value in result.bounds.tolist()]
    scales_cpu = result.act_scales.to(dtype=torch.float32)
    zeros_cpu = result.act_zeros.to(dtype=torch.float32)
    dynamic = bool(getattr(result, "activation_dynamic", False))
    bounds_cpu = result.bounds.to(dtype=torch.int64)
    code_lo = -(1 << (activation_bits - 1))
    code_hi = (1 << (activation_bits - 1)) - 1
    original_forward = module.forward

    def quantized_forward(self, x):
        source_dtype = x.dtype
        device = x.device
        shape = x.shape
        work = x.reshape(-1, shape[-1]).to(torch.float32)
        perm = perm_cpu.to(device=device)
        inv_perm = inv_perm_cpu.to(device=device)
        work = work.index_select(-1, perm)
        if dynamic:
            work = quantize_dequantize_activations_dynamic(
                work, bounds_cpu, activation_bits
            )
        else:
            scales = scales_cpu.to(device=device)
            zeros = zeros_cpu.to(device=device)
            for cluster in range(len(bounds) - 1):
                start = bounds[cluster]
                stop = bounds[cluster + 1]
                segment = work[:, start:stop]
                codes = (
                    torch.round(segment / scales[cluster]) + zeros[cluster]
                ).clamp(min=code_lo, max=code_hi)
                work[:, start:stop] = scales[cluster] * (
                    codes - zeros[cluster]
                )
        restored = work.index_select(-1, inv_perm).reshape(shape).to(source_dtype)
        return original_forward(restored)

    module.forward = MethodType(quantized_forward, module)
    module._rptq_replay_enabled = True


class RPTQProcessor(GPTQProcessor):
    """Captures calibrated activations and packs RPTQ cluster affine payloads."""

    task_cls = RPTQ
    linear_cls = RPTQLinear
    method = METHOD.RPTQ
    format = FORMAT.RPTQ

    calibration_dataset_owner = "RPTQProcessor"

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("RPTQProcessor's calibration_dataset cannot be modified")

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
        result.perm = move_to(result.perm, device=CPU)
        result.bounds = move_to(result.bounds, device=CPU)
        result.act_scales = move_to(result.act_scales, device=CPU)
        result.act_zeros = move_to(result.act_zeros, device=CPU)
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
        _enable_activation_replay(module.module, result)

        with self.lock:
            module.state["rptq_result"] = result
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
            result = module.state.pop("rptq_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = getattr(kernel, "SUPPORTS_BACKENDS", [BACKEND.RPTQ_TORCH])[0]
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
                f"RPTQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], rptq_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.RPTQ
        model.quantize_config.format = FORMAT.RPTQ
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "rptq"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["RPTQProcessor"]
