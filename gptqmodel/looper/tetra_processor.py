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
from ..nn_modules.qlinear.tetra_torch import TetraLinear
from ..quantization.config import FORMAT, METHOD, CalibrationConfig, QuantizeConfig
from ..quantization.tetra import Tetra
from ..utils.backend import BACKEND
from ..utils.fallback import normalize_fallback
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()


class TetraProcessor(SharedInputCaptureProcessor):
    """Captures activations and quantizes modules with the Tetra workflow."""

    supports_attention_sink_exclusion = False
    task_cls = Tetra
    linear_cls = TetraLinear
    method = METHOD.TETRA
    format = FORMAT.TETRA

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
        if calibration is not None and calibration.exclude_attention_sinks and not self.supports_attention_sink_exclusion:
            raise ValueError(
                "Tetra does not support `CalibrationConfig.exclude_attention_sinks`; leave it False."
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
        raise NotImplementedError("TetraProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)

        qcfg_clone = copy.deepcopy(self.qcfg)
        task = self.task_cls(module=module, qcfg=qcfg_clone)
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

        result.codes = to_cpu(result.codes)
        result.row_scales = to_cpu(result.row_scales)
        result.gain_centroids = to_cpu(result.gain_centroids)
        result.tail = to_cpu(result.tail)
        result.rotation_signs = to_cpu(result.rotation_signs)
        result.rotation_small = to_cpu(result.rotation_small)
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
            w_wq_diff = (
                module.weight.data.to(dtype=torch.float32)
                - replay_wq.to(dtype=torch.float32)
            )
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)

        with self.lock:
            module.state["tetra_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                module.state["wq"] = replay_wq.detach().to(device=CPU, copy=True)

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp=f"{self.qcfg.percdamp:.5f}",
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
            result = module.state.pop("tetra_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = (
            BACKEND.TETRA_TRITON
            if getattr(kernel, "QUANT_TYPE", None) == "tetra_triton"
            else self.linear_cls.SUPPORTS_BACKENDS[0]
        )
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
                f"TetraProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], tetra_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model.quantize_config.method = self.method
        model.quantize_config.format = self.format
        super().finalize(model=model, **kwargs)

    calibration_dataset_owner = "TetraProcessor"

    @classmethod
    def name(cls) -> str:
        return cls.method.value

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0
