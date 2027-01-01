# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import MethodType
from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.conv1d import is_conv1d

from ..looper.checkpoint_modules import is_packed_module
from ..looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from ..looper.loop_processor import bind_resolved_module_config
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.hooked_linear import StopForward
from ..nn_modules.qlinear.rptq import RPTQLinear
from ..quantization.config import FORMAT, METHOD
from ..quantization.rptq import RPTQ
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.p2p import safe_move_to
from ..utils.torch import CPU


log = setup_logger()

_RPTQ_DIFF_CHUNK_VALUES = 1 << 18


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
        if is_conv1d(module.module):
            return weight.t()
        return weight

    @staticmethod
    @torch.inference_mode()
    def _packed_replay_forward(linear, x: torch.Tensor) -> torch.Tensor:
        replay = linear._rptq_replay
        original_device = x.device
        x = safe_move_to(x, replay.rptq_codes.device)
        output = replay(x)
        # HookedLinear normally calls this inline after its projection. Its
        # capture and early-stop semantics also apply during packed replay.
        hook = getattr(linear, "forward_hook", None)
        if hook is not None:
            hook(linear, (x,), output)
            if getattr(linear, "forward_hook_last", False):
                raise StopForward("Forwarding stopped")
        return safe_move_to(output, original_device)

    def _install_packed_replay(self, module: NamedModule, task: RPTQ, result) -> None:
        linear = module.module
        replay = self.linear_cls(
            bits=result.bits,
            in_features=result.in_features,
            out_features=result.out_features,
            bias=getattr(linear, "bias", None) is not None,
            pack_dtype=task.qcfg.pack_dtype,
            dtype=module.module_dtype,
            activation_bits=result.activation_bits,
            activation_dynamic=result.activation_dynamic,
            clusters=result.clusters,
        )
        target = linear.weight.device
        if replay.rptq_codes.device != target:
            replay = replay.to(target)
        replay.pack(linear=linear, rptq_result=result)
        # A registered child follows the source during device moves and
        # replication. The replay method resolves the child on each replica.
        linear._rptq_replay = replay
        module.state["rptq_original_forward"] = linear.__dict__.get("forward")
        linear.forward = MethodType(self._packed_replay_forward, linear)

    @staticmethod
    def _weight_diff_fp32(weight: torch.Tensor, replay_weight: torch.Tensor) -> torch.Tensor:
        """Compute ``weight - replay_weight`` in FP32 with bounded row staging."""

        rows, columns = int(weight.shape[0]), int(weight.shape[1])
        diff = torch.empty((rows, columns), dtype=torch.float32, device=weight.device)
        rows_per_chunk = max(1, _RPTQ_DIFF_CHUNK_VALUES // max(1, columns))
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            diff[start:stop] = (
                weight[start:stop].to(dtype=torch.float32)
                - replay_weight[start:stop].to(dtype=torch.float32)
            )
        return diff

    @staticmethod
    def _remove_packed_replay(module: NamedModule) -> None:
        if "rptq_original_forward" not in module.state:
            return
        linear = module.module
        original = module.state.pop("rptq_original_forward")
        if original is None:
            linear.__dict__.pop("forward", None)
        else:
            linear.forward = original
        del linear._rptq_replay

    def prepare_layer_post_quantize(
        self, *, model: BaseQModel, layer_module: torch.nn.Module, layer_index: int,
        processed_modules: Dict[str, NamedModule], is_lm_head_module: bool,
    ) -> None:
        del model, layer_module, layer_index, is_lm_head_module
        for module in processed_modules.values():
            if isinstance(module, NamedModule):
                self._remove_packed_replay(module)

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
            w_wq_diff = self._weight_diff_fp32(module.weight.data, replay_wq)
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)
        self._install_packed_replay(module, task, result)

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
        self._remove_packed_replay(module)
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
