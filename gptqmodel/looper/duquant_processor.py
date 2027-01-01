# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DuQuant processor: capture rows, solve transforms, pack and replay."""

from __future__ import annotations

from types import MethodType
from typing import Any, Dict, Optional

import torch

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
from ..nn_modules.hooked_linear import StopForward
from ..nn_modules.qlinear.duquant import DuQuantLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.duquant import DuQuant
from ..utils.backend import BACKEND
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.p2p import safe_move_to
from ..utils.torch import CPU


log = setup_logger()


class DuQuantProcessor(GPTQProcessor):
    """Capture activation rows, solve DuQuant transforms and pack projections."""

    task_cls = DuQuant
    linear_cls = DuQuantLinear
    method = METHOD.DUQUANT
    format = FORMAT.DUQUANT

    calibration_dataset_owner = "DuQuantProcessor"
    checkpoint_subset_boundaries = False
    supports_attn_sink_weight = False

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
        raise NotImplementedError("DuQuantProcessor's calibration_dataset cannot be modified")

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
        task.named_module = module
        self.tasks[module.name] = task

    def _shared_input_task_enabled(self, task: Any) -> bool:
        return False

    def _shared_input_task_signature(self, task: Any) -> Optional[tuple]:
        return None

    @staticmethod
    def _result_to_cpu(result):
        result.codes = move_to(result.codes, device=CPU)
        result.delta = move_to(result.delta, device=CPU)
        result.zero = move_to(result.zero, device=CPU)
        result.smooth_scale = move_to(result.smooth_scale, device=CPU)
        result.perm = move_to(result.perm, device=CPU)
        result.rotations = move_to(result.rotations, device=CPU)
        return result

    @staticmethod
    @torch.inference_mode()
    def _packed_replay_forward(linear, x: torch.Tensor) -> torch.Tensor:
        replay = linear._dq_replay
        output = safe_move_to(replay(safe_move_to(x, replay.dq_codes.device)), x.device)
        hook = getattr(linear, "forward_hook", None)
        if hook is not None:
            hook(linear, (x,), output)
            if getattr(linear, "forward_hook_last", False):
                raise StopForward("Forwarding stopped")
        return output

    def _install_replay(self, module: NamedModule, result, *, dtype, pack_dtype):
        linear = module.module
        replay = self.linear_cls(
            bits=result.bits,
            in_features=result.in_features,
            out_features=result.out_features,
            bias=linear.bias is not None,
            group_size=-1,
            desc_act=False,
            sym=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            backend=BACKEND.DUQUANT_TORCH,
            format=FORMAT.DUQUANT,
            activation_bits=result.activation_bits,
            block_size=result.block_size,
            shared_rotation=result.shared_rotation,
            clip_ratio_activation=result.clip_ratio_activation,
            layout_version=result.layout_version,
        )
        target = linear.weight.device
        if replay.dq_codes.device != target:
            replay = replay.to(target)
        replay.pack(linear=linear, duquant_result=result)
        module.state["dq_original_forward"] = linear.__dict__.get("forward")
        linear._dq_replay = replay
        linear.forward = MethodType(self._packed_replay_forward, linear)

    @staticmethod
    def _effective_weight_diff(weight: torch.Tensor, replay: DuQuantLinear):
        """Stage ``weight - replay_effective_weight`` in bounded row chunks."""

        expected = (replay.out_features, replay.in_features)
        if tuple(weight.shape) != expected:
            effective = replay.effective_weight().to(device=CPU)
            return (
                weight.to(dtype=torch.float32, device=CPU) - effective,
                effective.to(dtype=weight.dtype, copy=True),
            )
        diff = torch.empty(expected, dtype=torch.float32, device=CPU)
        wq = torch.empty(expected, dtype=weight.dtype, device=CPU)
        effective_buf = None
        source_buf = None
        for start, stop, chunk in replay.iter_effective_weight_chunks():
            rows = stop - start
            if effective_buf is None or effective_buf.shape[0] < rows:
                effective_buf = torch.empty(
                    (rows, replay.in_features), dtype=torch.float32, device=CPU
                )
                source_buf = torch.empty_like(effective_buf)
            effective = effective_buf[:rows]
            source = source_buf[:rows]
            effective.copy_(chunk)
            source.copy_(weight[start:stop])
            torch.sub(source, effective, out=diff[start:stop])
            wq[start:stop].copy_(effective)
            del chunk
        return diff, wq

    @staticmethod
    def _remove_replay(module: NamedModule) -> None:
        if "dq_original_forward" not in module.state:
            return
        linear = module.module
        original = module.state.pop("dq_original_forward")
        if original is None:
            linear.__dict__.pop("forward", None)
        else:
            linear.forward = original
        if hasattr(linear, "_dq_replay"):
            del linear._dq_replay

    def prepare_layer_post_quantize(
        self,
        *,
        model: BaseQModel,
        layer_module: torch.nn.Module,
        layer_index: int,
        processed_modules: Dict[str, NamedModule],
        is_lm_head_module: bool,
    ) -> None:
        del model, layer_module, layer_index, is_lm_head_module
        for module in processed_modules.values():
            if isinstance(module, NamedModule):
                self._remove_replay(module)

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

        result = self._result_to_cpu(result)
        self._install_replay(
            module,
            result,
            dtype=getattr(module, "module_dtype", torch.float32),
            pack_dtype=task.qcfg.pack_dtype,
        )

        with self.lock:
            module.state["duquant_result"] = result
            if self.calculate_w_wq_diff:
                diff, wq = self._effective_weight_diff(module.weight.data, module.module._dq_replay)
                module.state["w_wq_diff"] = diff
                module.state["wq"] = wq

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp="0.00000",
            duration=duration,
        )

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        self._remove_replay(module)
        with self.lock:
            result = module.state.pop("duquant_result", None)
            module.state.pop("w", None)
        if result is None:
            raise RuntimeError(f"DuQuantProcessor: module `{module.full_name}` has no packed result.")
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
            module.state.pop("w_wq_diff", None)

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
                f"DuQuantProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(
                linear=layers[module.full_name],
                duquant_result=result,
            )
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        model.quantize_config.method = METHOD.DUQUANT
        model.quantize_config.format = FORMAT.DUQUANT
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "duquant"

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and getattr(task, "fwd_counter", 0) > 0)

    def _release_run_data(self):
        for task in getattr(self, "tasks", {}).values():
            named = getattr(task, "named_module", None)
            if isinstance(named, NamedModule):
                self._remove_replay(named)
                with self.lock:
                    named.state.pop("duquant_result", None)
                    named.state.pop("wq", None)
                    named.state.pop("w_wq_diff", None)
        super()._release_run_data()


__all__ = ["DuQuantProcessor"]
