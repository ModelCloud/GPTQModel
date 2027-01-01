# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from types import MethodType
from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.conv1d import Conv1D

from ..looper.checkpoint_modules import is_packed_module
from ..looper.gptq_processor import GPTQProcessor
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
from ..nn_modules.qlinear.aaac import AAACLinear
from ..quantization.aaac import AAAC
from ..quantization.aaac_codec import decode_weight_tile, padded_in_features, scale_type_for_group_size
from ..quantization.config import FORMAT, METHOD
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.p2p import safe_move_to
from ..utils.torch import CPU
from .module_coverage import record_runtime_dynamic_exclusion


log = setup_logger()

_COPY_TILE_ELEMENTS = 1 << 18


class AAACProcessor(GPTQProcessor):
    """Captures calibrated activations and packs AAAC adaptive codebooks."""

    task_cls = AAAC
    linear_cls = AAACLinear
    method = METHOD.AAAC
    format = FORMAT.AAAC

    calibration_dataset_owner = "AAACProcessor"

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
        raise NotImplementedError("AAACProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del fallback, kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)
        qcfg_clone = copy(self.qcfg)
        for name in ("bits", "group_size", "selection_group_size", "outer_iters", "inner_iters"):
            setattr(qcfg_clone, name, resolved_cfg.get(name, getattr(qcfg_clone, name)))
        qcfg_clone.scale_type = scale_type_for_group_size(qcfg_clone.group_size)
        task = self.task_cls(module=module, qcfg=qcfg_clone)
        # The processor rebuilds the dense copies from bounded payload tiles
        # when needed, so the solver skips the full decoded weight unless EoRA
        # consumes it as a residual.
        task.return_quantized_weight = bool(self.calculate_w_wq_diff)
        self.tasks[module.name] = task

    def _shared_input_task_enabled(self, task: Any) -> bool:
        del task
        return False

    def _shared_input_task_signature(self, task: Any) -> Optional[tuple]:
        del task
        return None

    @staticmethod
    def _result_to_cpu(result):
        result.indices = move_to(result.indices, device=CPU)
        result.scales = move_to(result.scales, device=CPU)
        result.tables = move_to(result.tables, device=CPU)
        if result.selection is not None:
            result.selection = move_to(result.selection, device=CPU)
        result.quantized_weight = None
        return result

    @staticmethod
    @torch.inference_mode()
    def _packed_replay_forward(linear, x: torch.Tensor) -> torch.Tensor:
        replay = linear._aaac_replay
        output = safe_move_to(replay(safe_move_to(x, replay.aaac_indices.device)), x.device)
        hook = getattr(linear, "forward_hook", None)
        if hook is not None:
            hook(linear, (x,), output)
            if getattr(linear, "forward_hook_last", False):
                raise StopForward("Forwarding stopped")
        return output

    def _install_packed_replay(self, module: NamedModule, task: AAAC, result) -> None:
        linear = module.module
        replay = self.linear_cls(
            bits=result.bits,
            in_features=result.in_features,
            out_features=result.out_features,
            bias=linear.bias is not None,
            group_size=result.group_size,
            selection_group_size=result.selection_group_size,
            pack_dtype=task.qcfg.pack_dtype,
            dtype=module.module_dtype,
            device=linear.weight.device,
        )
        replay.pack(linear=linear, aaac_result=result)
        # Resolve a registered child on each replica during calibration.
        linear._aaac_replay = replay
        module.state["aaac_original_forward"] = linear.__dict__.get("forward")
        linear.forward = MethodType(self._packed_replay_forward, linear)

    @staticmethod
    @torch.no_grad()
    def _decoded_copies(module: NamedModule, result):
        """Build the FP32 residual and module-dtype copy from payload tiles."""

        transposed = isinstance(module.module, Conv1D)
        weight = module.weight.data
        source = weight.t() if transposed else weight
        decoded_full = result.quantized_weight
        if decoded_full is not None:
            diff = source.to(dtype=torch.float32, copy=True)
            diff.sub_(decoded_full)
            wq = decoded_full.to(device=CPU, dtype=module.module_dtype)
            if transposed:
                diff = diff.t()
                wq = wq.t()
            return diff, wq

        selection = None if result.selection_group_size == result.group_size else result.selection
        padded = padded_in_features(result.in_features, result.group_size)
        # One 1 MiB FP32 tile keeps the residual and weight copies bounded
        # independently of the layer size.
        tile_rows = max(1, _COPY_TILE_ELEMENTS // max(1, padded))
        diff = torch.empty(
            (result.out_features, result.in_features),
            dtype=torch.float32,
            device=result.indices.device,
        )
        wq = torch.empty(
            (result.out_features, result.in_features),
            dtype=module.module_dtype,
            device=CPU,
        )
        for start in range(0, result.out_features, tile_rows):
            stop = min(start + tile_rows, result.out_features)
            decoded = decode_weight_tile(
                result.indices,
                result.scales,
                result.tables,
                selection,
                out_features=result.out_features,
                in_features=result.in_features,
                group_size=result.group_size,
                selection_group_size=result.selection_group_size,
                row_start=start,
                row_end=stop,
                dtype=torch.float32,
            )
            diff[start:stop].copy_(source[start:stop].to(dtype=torch.float32))
            diff[start:stop].sub_(decoded)
            tile_wq = decoded.to(dtype=module.module_dtype).to(device=CPU)
            wq[start:stop].copy_(tile_wq)
            del decoded, tile_wq
        if transposed:
            diff = diff.t()
            wq = wq.t()
        return diff, wq

    @staticmethod
    def _remove_packed_replay(module: NamedModule) -> None:
        if "aaac_original_forward" not in module.state:
            return
        linear = module.module
        original = module.state.pop("aaac_original_forward")
        if original is None:
            linear.__dict__.pop("forward", None)
        else:
            linear.forward = original
        del linear._aaac_replay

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

        if result.skipped:
            with self.lock:
                record_runtime_dynamic_exclusion(self.qcfg, module.full_name, exact=True)
            log.info("AAAC retains %s at its source dtype (%s).", module.full_name, result.stats["skip_reason"])
            self.record_stat_row(
                module,
                loss=avg_loss,
                nsamples=nsamples,
                damp=f"{result.stats.get('damp', 0.0):.5f}",
                duration=duration,
            )
            return

        w_wq_diff = None
        wq = None
        if self.calculate_w_wq_diff:
            w_wq_diff, wq = self._decoded_copies(module, result)

        result = self._result_to_cpu(result)
        self._install_packed_replay(module, task, result)

        with self.lock:
            module.state["aaac_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                module.state["wq"] = wq

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp=f"{result.stats.get('damp', 0.0):.5f}",
            duration=duration,
        )

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        self._remove_packed_replay(module)
        with self.lock:
            result = module.state.pop("aaac_result", None)
        if result is None:
            return
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        with self.lock:
            module.state.pop("w", None)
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
                f"AAACProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(linear=layers[module.full_name], aaac_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.AAAC
        model.quantize_config.format = FORMAT.AAAC
        # Skip GPTQProcessor.finalize, which rewrites the method to GPTQ.
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    @classmethod
    def name(cls) -> str:
        return "aaac"

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and getattr(task, "fwd_counter", 0) > 0)


__all__ = ["AAACProcessor"]
