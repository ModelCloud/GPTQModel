# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, Optional

import torch

from ..looper.checkpoint_modules import is_packed_module
from ..looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from ..looper.loop_processor import bind_resolved_module_config
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.mixllm import MixLLMLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.mixllm import MixLLM
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()
_DIFF_CHUNK_ELEMENTS = 3 << 20


class MixLLMProcessor(GPTQProcessor):
    """Captures calibration inputs and packs MixLLM mixed-precision layers."""

    task_cls = MixLLM
    linear_cls = MixLLMLinear
    method = METHOD.MIXLLM
    format = FORMAT.MIXLLM

    calibration_dataset_owner = "MixLLMProcessor"

    def __init__(self, tokenizer, qcfg, calibration, forward=None, calculate_w_wq_diff=False, *, mixllm_high_rows=None):
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
            calculate_w_wq_diff=calculate_w_wq_diff,
        )
        self.mixllm_high_rows = {} if mixllm_high_rows is None else dict(mixllm_high_rows)

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("MixLLMProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        qcfg_clone = clone_gptq_config_for_module(
            self.qcfg, module.full_name, fallback=fallback, resolved_cfg=resolved_cfg
        )
        if qcfg_clone is None:
            return
        bind_resolved_module_config(module, resolved_cfg)
        self.qcfg_dynamic = qcfg_clone
        high_rows = self.mixllm_high_rows.get(module.full_name, [])
        task = self.task_cls(
            module=module, qcfg=qcfg_clone, high_rows=high_rows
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
        for name in (
            "w4_codes", "w4_scales", "w4_zeros", "w8_codes", "w8_scales",
            "low_indices", "high_indices",
        ):
            setattr(result, name, move_to(getattr(result, name), device=CPU))
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        del module
        return weight

    @staticmethod
    def _w_wq_diff(weight: torch.Tensor, replay_weight: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` plane in bounded row chunks.

        Both operands are widened per chunk so the full FP16/BF16 casts never
        coexist with the full FP32 result.
        """

        rows, columns = weight.shape
        out = torch.empty((rows, columns), dtype=torch.float32, device=weight.device)
        if rows == 0 or columns == 0:
            return out
        chunk_rows = max(1, _DIFF_CHUNK_ELEMENTS // columns)
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            source = weight[start:stop].to(torch.float32)
            replay = replay_weight[start:stop].to(torch.float32)
            torch.sub(source, replay, out=out[start:stop])
            del source, replay
        return out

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
            nsamples = int(getattr(task, "fwd_counter", 0))
        finally:
            task.free()
        replay_wq = self._replay_weight(module, result.quantized_weight)
        if self.calculate_w_wq_diff:
            w_wq_diff = self._w_wq_diff(module.weight.data, replay_wq)
        else:
            w_wq_diff = None
        result = self._result_to_cpu(result)
        with self.lock:
            module.state["mixllm_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                # EoRA consumes the reconstruction on its execution device and
                # stores its own CPU copy after applying the low-rank update.
                # Keep the alias here instead of copying the full weight twice.
                module.state["wq"] = replay_wq.detach()
        self.record_stat_row(
            module, loss=avg_loss, nsamples=nsamples, damp="0.00000", duration=duration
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
            result = module.state.pop("mixllm_result")
        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = kernel.CONSTRAINTS.backends[0]
        init_kwargs = dict(self.qcfg.quant_linear_init_kwargs())
        qmodule = self.build_quant_module(
            module, model, kernel, backend=backend, init_kwargs=init_kwargs,
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"MixLLMProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], mixllm_result=result)
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        self.mixllm_high_rows.clear()
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.MIXLLM
        model.quantize_config.format = FORMAT.MIXLLM
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "mixllm"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["MixLLMProcessor"]
