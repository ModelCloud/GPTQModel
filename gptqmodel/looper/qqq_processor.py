# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import sys
from typing import Callable, Dict, Optional, Tuple

import torch
from torch.nn import Module

from ..looper.loop_processor import (
    DTYPE_SIZE_COLUMN,
    MODULE_FEATURE_COLUMN,
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
    get_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..looper.shared_input import SharedInputCaptureProcessor
from ..models import BaseQModel
from ..models._const import DEVICE
from ..models.writer import (
    PROCESS_LOG_FWD_TIME,
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    PROCESS_LOG_NAME,
    PROCESS_LOG_TIME,
    QUANT_LOG_DAMP,
    QUANT_LOG_LOSS,
    QUANT_LOG_NSAMPLES,
)
from ..nn_modules.qlinear.qqq import QQQ_ROCM_UNSUPPORTED, QQQLinear, QQQTorchLinear
from ..quantization.config import (
    METHOD,
    CalibrationConfig,
    QuantizeConfig,
    apply_scalar_module_overrides,
    resolve_quant_format,
)
from ..quantization.qqq import QQQ
from ..utils.backend import BACKEND
from ..utils.fallback import normalize_fallback
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import create_quant_module, install_quant_module, move_to, pack_module
from ..utils.module_locks import parent_module_lock
from ..utils.rocm import IS_ROCM
from ..utils.torch import CPU


log = setup_logger()

class QQQProcessor(SharedInputCaptureProcessor):
    """Captures activations and quantizes modules with the QQQ workflow."""

    offloads_finalized_modules = True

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
        backend: Optional[BACKEND] = BACKEND.AUTO,
    ):
        """Initializes QQQ processing and optional weight-delta tracking."""

        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )
        self._init_shared_input_capture()

        self.calculate_w_wq_diff = calculate_w_wq_diff
        self.avg_losses = []
        from ..utils.backend import normalize_backend

        self.requested_backend = normalize_backend(backend, quant_method=self.qcfg.method)
        if self.requested_backend not in (None, BACKEND.AUTO, BACKEND.QQQ, BACKEND.QQQ_TORCH):
            raise ValueError("QQQ quantization requires QQQ or QQQ_TORCH backend")

    def _quant_linear_kernel(self, dtype: Optional[torch.dtype] = None):
        """Select the in-memory QQQ kernel for ``dtype`` activations.

        ``QQQLinear`` is an FP16-only kernel; the reload path already rejects
        it for a BF16 model through ``SUPPORTS_DTYPES``. The in-memory module
        must follow the same declaration or ``quantize()`` leaves a model whose
        first forward raises ``NotImplementedError``.
        """
        requested_backend = getattr(self, "requested_backend", BACKEND.AUTO)
        if requested_backend == BACKEND.QQQ_TORCH or sys.platform == "darwin":
            return QQQTorchLinear, BACKEND.QQQ_TORCH
        # QQQ's Marlin-derived W4A8 kernel is CUDA-only in practice; its JIT
        # extension uses CUDA inline PTX that hipcc cannot compile for gfx120*.
        # An explicit BACKEND.QQQ request on ROCm is a user error, so report it
        # here rather than failing later inside the pack/forward path.
        if IS_ROCM:
            if requested_backend == BACKEND.QQQ:
                raise NotImplementedError(QQQ_ROCM_UNSUPPORTED)
            return QQQTorchLinear, BACKEND.QQQ_TORCH
        device = self.qcfg.device
        if isinstance(device, DEVICE):
            if device in (DEVICE.CPU, DEVICE.NPU):
                return QQQTorchLinear, BACKEND.QQQ_TORCH
        elif isinstance(device, torch.device):
            if device.type in ("cpu", "npu"):
                return QQQTorchLinear, BACKEND.QQQ_TORCH
        elif isinstance(device, str) and device.split(":")[0].lower() in ("cpu", "npu"):
            return QQQTorchLinear, BACKEND.QQQ_TORCH

        if not QQQLinear.supports_dtype(dtype):
            if requested_backend == BACKEND.QQQ:
                raise NotImplementedError(
                    f"QQQ (BACKEND.QQQ) only supports `{QQQLinear.SUPPORTS_DTYPES}` "
                    f"activations; the model dtype is `{dtype}`. Use "
                    "BACKEND.QQQ_TORCH, which AUTO selects for non-FP16 models."
                )
            return QQQTorchLinear, BACKEND.QQQ_TORCH
        return QQQLinear, BACKEND.QQQ

    def set_calibration_dataset(self, calibration_dataset):
        """Rejects dataset replacement because QQQ capture is fixed at construction."""

        raise NotImplementedError("QQQProcessor's calibration_dataset cannot be modified")

    def _validate_module_shape(self, module: NamedModule) -> None:
        """Reject a module the selected QQQ kernel cannot pack.

        QQQ's kernels tile both the contraction and the output axis
        (``IN_OUTPUT_FEATURES_DIVISIBLE_BY``), but that contract was only
        enforced inside ``create_quant_module`` during finalize, i.e. after the
        whole calibration had run. A FalconMamba/Mamba ``x_proj`` (8192 -> 288)
        therefore lost an entire 7B calibration to a shape error that could be
        reported in the first layer (issue #4567). Unlike AWQ, no QQQ kernel
        accepts an arbitrary width, so the run fails here instead of leaving the
        module dense by surprise.
        """

        state = getattr(module, "state", None) or {}
        if state.get("capture_only"):
            # Forward-only capture modules are never packed, so their shape
            # does not have to satisfy the kernel tile contract.
            return
        in_features = int(getattr(module, "in_features", 0) or 0)
        out_features = int(getattr(module, "out_features", 0) or 0)
        if in_features <= 0 or out_features <= 0:
            return
        weight = getattr(module, "weight", None)
        dtype = weight.dtype if isinstance(weight, torch.Tensor) else None
        kernel, _backend = self._quant_linear_kernel(dtype)
        tiles = getattr(kernel, "IN_OUTPUT_FEATURES_DIVISIBLE_BY", None) or ()
        if not tiles:
            return
        if any(
            in_features % thread_k == 0 and out_features % thread_n == 0
            for thread_k, thread_n in tiles
        ):
            return
        raise ValueError(
            f"QQQ cannot pack module `{module.full_name}`: {in_features} -> {out_features} "
            f"does not satisfy any {kernel.__name__}.IN_OUTPUT_FEATURES_DIVISIBLE_BY tile "
            f"{tuple(tiles)}. Exclude it with a `-:` dynamic rule, or quantize with a "
            "backend whose kernel supports this shape."
        )

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        """Builds the per-module QQQ task after applying dynamic overrides."""

        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)
        # Fail on the first un-packable module instead of in finalize, after
        # every layer was calibrated (issue #4567).
        self._validate_module_shape(module)

        qcfg_clone = copy.deepcopy(self.qcfg)
        apply_scalar_module_overrides(qcfg_clone, resolved_cfg)

        tmp = QQQ(module=module, qcfg=qcfg_clone)

        # A per-module `dynamic` fallback override outranks the processor-level
        # fallback, so it is merged as the value rather than as the default.
        tmp.fallback = normalize_fallback(
            resolved_cfg.get("fallback", None),
            normalize_fallback(fallback, qcfg_clone.fallback),
        )
        tmp.expected_nsamples = getattr(self, "total_calibration_tokens", None)

        if qcfg_clone.mse.norm > 0.0:
            mse = True
            norm = qcfg_clone.mse.norm
        else:
            mse = False
            norm = 100
        tmp.quantizer.configure(
            qcfg_clone.bits,
            perchannel=True,
            sym=qcfg_clone.sym,
            mse=mse,
            norm=norm,
            groupsize=qcfg_clone.group_size,
        )

        self.tasks[module.name] = tmp

    def is_skipped(self, module: NamedModule) -> bool:
        """Reports whether preprocessing omitted this module from QQQ work."""

        # gptq has no dynamic method of full override (removal)
        t = self.tasks.get(module.name, False)
        if not t:
            return True
        else:
            return False

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Returns the forward hook that feeds captured batches into the QQQ task."""

        if self.shared_input_leader(name) is not None:
            def skip(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                """Follower of a shared-input group: the leader collects this Hessian."""

                del inp, out
            return skip

        def tmp(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            """Records one activation batch for QQQ statistics accumulation."""

            # gptq is mutable.
            q = self.tasks[name]  # noqa: F821
            q.add_batch(self.calibration_rows(inp[0].data), out.data)  # noqa: F821
        return tmp

    def _shared_input_task_enabled(self, task: QQQ) -> bool:
        # QQQ's GSQ path consumes its own calibration moments rather than the
        # GPTQ-style Hessian, so a plain H copy would not make the follower
        # numerically equal to an independent capture.
        return not getattr(task, "_gsq_enabled", False)

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        """Runs QQQ quantization for one module and stores pack-ready tensors."""

        base_title = f"Quantizing {module.name} in layer"
        self.draw_progress(base_title)
        qqq = self.tasks

        # logger.info(f"Quantizing module START: {name}, {gptq[name].shape()}")
        ## Need to return the quantized_weight for offloading
        q = qqq[module.name]
        try:
            wq, q_scales, q_zeros, q_g_idx, duration, avg_loss, damp_percent, q_scales_extra, nsamples = q.quantize()
            if getattr(q, "gsq_diagnostics", None) is not None:
                module.state["gsq_diagnostics"] = q.gsq_diagnostics
        finally:
            q.free()

        q_scales = q_scales.to(CPU)
        q_zeros = q_zeros.to(CPU)
        q_g_idx = q_g_idx.to(CPU)

        ## Assign the quantized weight to the weight
        #gptq[name].layer.weight.data = q_full_weight.to(device=gptq[name].device)

        ## Offload the quantized weight to CPU for EoRA
        #quantized_weights['model.layers.%d.%s' % (module_index, name)] = q_full_weights.cpu()

        # if task is not None:
        #     task.get_logger().report_scalar(
        #         title='Quantization Loss',
        #         series=f'layer_{module_index}_loss',
        #         value=avg_loss,
        #         iteration=name_index,
        #     )
        #
        #     task.get_logger().report_scalar(
        #         title='Quantization Time',
        #         series=f'layer_{module_index}_time',
        #         value=duration,
        #         iteration=name_index,
        #     )
        if isinstance(avg_loss, str):
            loss_display = avg_loss
        else:
            loss_display = f"{avg_loss:.10f}" if isinstance(avg_loss, (int, float)) else "unknown"

        stat = {
            PROCESS_LOG_NAME:  self.name(),
            PROCESS_LOG_LAYER: module.layer_index,
            PROCESS_LOG_MODULE: module.name,
            MODULE_FEATURE_COLUMN: self.module_feature_summary(module),
            DTYPE_SIZE_COLUMN: self.module_dtype_size_summary(module),
            QUANT_LOG_LOSS: loss_display,
            QUANT_LOG_NSAMPLES: f"{nsamples}",
            QUANT_LOG_DAMP: f"{damp_percent:.5f}",
            PROCESS_LOG_TIME: f"{duration:.3f}",
            PROCESS_LOG_FWD_TIME: self.formatted_fwd_time(),
        }

        if self.qcfg.dynamic is not None:
            stat["dynamic"] = self.qcfg.dynamic_get(layer_name=module.full_name)

        with self.lock:
            self.durations.append(duration)
            if isinstance(avg_loss, (int, float)):
                self.avg_losses.append(avg_loss)
            self.module_names.append(f"layer-{module.layer_index}-{module.name}")
            self.log.append(stat)

        self.log_new_row(stat)

        with self.lock:
            module.state.update({"q_scales": q_scales})
            module.state.update({"q_zeros": q_zeros})
            module.state.update({"q_g_idx": q_g_idx})
            module.state.update({"q_scales_extra": q_scales_extra})

        if self.calculate_w_wq_diff:
            if module.weight.data.dtype == torch.float16:
                # diff in float16
                w_wq_diff = module.weight.data - wq
            else:
                # diff in float32
                w_wq_diff = module.weight.data.to(dtype=torch.float32) - wq.to(dtype=torch.float32)

            with self.lock:
                module.state.update({
                    "w_wq_diff": w_wq_diff,
                    # EoRA may rematerialize the module before consuming this.
                    "wq": wq.detach().to(device=CPU, copy=True),
                })

        # with torch_streamCtx(DEVICE_0_STREAM):
        #     wq = wq.to(device=DEVICE_0, non_blocking=True) # move to d0 for post quant inference
        # wq = wq.to(device=DEVICE_0, non_blocking=False)

        # prepare for module.forward post generate
        module.weight.data = wq

    # submodule_finalized is called in reverse after all next sequential processes are called
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Creates the quantized module and packs the saved QQQ tensors into it."""

        # generate complete, safe to move to cpu
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)
        module.state.pop("w", None) # no need for original weights now

        # cleanup all memory or states vars persistently added by this processor
        with self.lock:
            module.state.pop("w", None)  #
            module.state.pop("w_wq_diff", None)

            q_zeros = module.state.pop("q_zeros")
            q_scales = module.state.pop("q_scales")
            q_g_idx = module.state.pop("q_g_idx")
            q_scales_extra = module.state.pop("q_scales_extra")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        quant_linear_cls, backend = self._quant_linear_kernel(dtype=module.weight.dtype)

        # replace module with quantized module
        with log_time_block(
            "create_quant_module",
            logger=log,
            module_name=module_label,
        ):
            qmodule = create_quant_module(
                name=module.full_name,
                linear_cls=quant_linear_cls,
                bits=self.qcfg.runtime_bits,
                desc_act=self.qcfg.desc_act,
                dynamic=self.qcfg.dynamic,
                group_size=self.qcfg.group_size,
                module=model.model,
                submodule=module,
                sym=self.qcfg.sym,
                device=self.qcfg.device,
                lm_head_name=model.lm_head,
                pack_dtype=self.qcfg.pack_dtype,
                format=resolve_quant_format(self.qcfg.format, self.qcfg.method),
                backend=backend,
                register_buffers=False,
                resolved_module_config=get_resolved_module_config(module),
                install=False,
            )

        if qmodule is None:
            raise RuntimeError(
                f"QQQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        # pack module
        qModules = (
            {module.full_name: qmodule}
            if isinstance(qmodule, quant_linear_cls)
            else {}
        )
        with log_time_block(
            "pack",
            logger=log,
            module_name=module_label,
        ):
            pack_module(
                name=module.full_name,
                qModules=qModules,
                q_scales=q_scales,
                q_zeros=q_zeros,
                q_g_idx=q_g_idx,
                layers=layers,
                quant_linear_cls=quant_linear_cls,
                lock=self.lock,
                q_scales_extra=q_scales_extra,
                quantize_config=self.qcfg,
                device=module.state.get("quant_device"),
            )

        # TODO: store module quant results in module, not global processor result
        with self.lock:
            self.result_pop(module.full_name)

        # Publish the packed kernel with one assignment; installing it before
        # packing left an unusable projection behind when packing was
        # interrupted (issue #5089).
        with parent_module_lock(module.full_name):
            install_quant_module(model.model, module.full_name, qmodule)
        module.unregister_parameter("weight")

    def finalize(self, model: BaseQModel, **kwargs):
        """Marks the model as QQQ-quantized and runs shared finalization logic."""

        # set quantized state
        model.quantized = True

        model.quantize_config.method = METHOD.QQQ

        super().finalize(model=model, **kwargs)

    def verify_calibration_dataset(self, processor_index: int) -> bool:
        """Ensures QQQ received calibration data before the quantization loop starts."""

        if self.calibration_dataset is None:
            raise ValueError("GPTQProcessor's calibration_dataset must be provided.")
        else:
            return True

    @classmethod
    def name(cls) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "qqq"

    def has_captured_input_ids(self, name: str) -> bool:
        """Reports whether the module saw at least one captured forward batch."""

        return self.tasks[name].fwd_counter > 0
