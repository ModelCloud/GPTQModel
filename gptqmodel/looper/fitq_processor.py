# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Callable, Dict, Optional, Tuple

import torch
from torch.nn import Module

from gptqmodel_torch.conv1d import Conv1D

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
from ..nn_modules.qlinear.fitq import FITQLinear
from ..quantization.config import FORMAT, METHOD, CalibrationConfig, QuantizeConfig
from ..quantization.fitq import FITQ
from ..utils.fallback import normalize_fallback
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()

_DIFF_CHUNK_ELEMENTS = 1 << 22


class FITQProcessor(SharedInputCaptureProcessor):
    """Captures activations and quantizes modules into FITQ trellis tiles."""

    lifecycle = ProcessorLifecycleConfig(
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.PRIMARY,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
    ):
        if calibration is not None and calibration.has_attn_sink_exclusion:
            raise ValueError(
                "FITQ does not support `SinkTokenPolicy.exclude`; leave it False."
            )
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )
        self._init_shared_input_capture()
        self.calculate_w_wq_diff = calculate_w_wq_diff
        self.avg_losses = []

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("FITQProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)

        qcfg_clone = copy.deepcopy(self.qcfg)
        task = FITQ(module=module, qcfg=qcfg_clone, bits=resolved_cfg.get("bits", qcfg_clone.bits))
        task.fallback = normalize_fallback(
            resolved_cfg.get("fallback", None),
            normalize_fallback(fallback, qcfg_clone.fallback),
        )
        task.expected_nsamples = getattr(self, "total_calibration_tokens", None)
        self.tasks[module.name] = task

    def is_skipped(self, module: NamedModule) -> bool:
        task = self.tasks.get(module.name, False)
        return task == False  # noqa: E712

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        if self.shared_input_leader(name) is not None:
            def skip(_, inp, out):
                del inp, out
            return skip

        def hook(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            task = self.tasks[name]
            task.add_batch(self.calibration_rows(inp[0].data), out.data)
        return hook

    @staticmethod
    def _result_to_cpu(result):
        def to_cpu(value):
            if isinstance(value, dict):
                return {key: to_cpu(item) for key, item in value.items()}
            if isinstance(value, torch.Tensor):
                return move_to(value, device=CPU)
            return value

        result.streams = to_cpu(result.streams)
        result.s_row = to_cpu(result.s_row)
        result.sign_in = to_cpu(result.sign_in)
        result.sign_out = to_cpu(result.sign_out)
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

        if weight.ndim != 2 or tuple(weight.shape) != tuple(replay_wq.shape):
            return weight.to(dtype=torch.float32) - replay_wq.to(dtype=torch.float32)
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
            chunk.sub_(replay_wq[start:stop])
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

        base_title = f"Quantizing {module.name} in layer"
        self.draw_progress(base_title)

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
            module.state["fitq_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                # EoRA consumes this tensor before the layer leaves the device
                # and moves its final copy to CPU itself.  Keep the replay
                # tensor's storage instead of materializing a second full CPU
                # weight while the device replay copy is still live.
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
            result = module.state.pop("fitq_result")
        if self.calculate_w_wq_diff:
            # Release the EoRA difference before materializing the CPU weight.
            module.weight.data = wq.to(CPU)
            del wq
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or FITQLinear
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
                f"FITQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], fitq_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model.quantize_config.method = METHOD.FITQ
        model.quantize_config.format = FORMAT.FITQ
        super().finalize(model=model, **kwargs)

    calibration_dataset_owner = "FITQProcessor"

    @classmethod
    def name(cls) -> str:
        return "fitq"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0
