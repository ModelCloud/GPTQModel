# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import threading
import time
from typing import Optional

import torch

from ..looper.loop_processor import (
    DTYPE_SIZE_COLUMN,
    MODULE_FEATURE_COLUMN,
    CheckpointSupport,
    ForwardConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
    get_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..models._const import CPU, normalize_device
from ..models.writer import (
    PROCESS_LOG_FWD_TIME,
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    PROCESS_LOG_NAME,
    PROCESS_LOG_TIME,
    PROCESS_USED_MEMORY,
    QUANT_LOG_DAMP,
    QUANT_LOG_LOSS,
    QUANT_LOG_NSAMPLES,
)
from ..nn_modules.qlinear.torch import TorchQuantEmbeddings
from ..quantization.config import (
    METHOD,
    BitsAndBytesConfig,
    CalibrationConfig,
    CPTCConfig,
    GGUFConfig,
    NF12Config,
    RTNConfig,
    SINQConfig,
    clone_weight_only_config_for_module,
    resolve_quant_format,
)
from ..quantization.rtn import RTN
from ..quantization.sinq import SINQ
from ..utils.backend import BACKEND
from ..utils.importer import select_quant_linear
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import pack_module
from ..utils.module_locks import parent_module_lock


log = setup_logger()

WeightOnlyProcessorConfig = (
    RTNConfig | SINQConfig | GGUFConfig | BitsAndBytesConfig | NF12Config | CPTCConfig
)


def _mean_abs_error(reference: torch.Tensor, dequantized: torch.Tensor) -> float:
    """Measure dequantization error on the dequantized tensor's device."""

    compute_device = dequantized.device
    dequantized = dequantized.detach().to(dtype=torch.float32)
    reference = reference.detach().to(device=compute_device, dtype=torch.float32)
    return (dequantized - reference).abs().mean().item()


class WeightOnlyProcessor(LoopProcessor):
    """Process weight-only modules without entering activation-based quantization flows."""

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=False,
            replay_after_process=False,
        ),
        checkpointing=CheckpointSupport.PRIMARY,
    )
    # WeightOnlyLooper packs every subset before its boundary.
    checkpoint_subset_boundaries = True

    def __init__(
        self,
        tokenizer,
        qcfg: WeightOnlyProcessorConfig,
        forward: Optional[ForwardConfig] = None,
        *,
        measure_weight_error: bool = False,
        cptc_hessian_sketches=None,
        sinq_awq_scales: Optional[dict[str, torch.Tensor]] = None,
    ):
        """Initialize the processor for weight-only quantization.

        ``measure_weight_error`` opts into the direct-pack weight-error MAE
        diagnostic. It reconstructs every dense weight, so it is off by
        default and never changes the packed payload.
        """

        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=CalibrationConfig(),
            forward=forward,
        )
        self.lock = threading.Lock()
        self.measure_weight_error = bool(measure_weight_error)
        self.cptc_hessian_sketches = cptc_hessian_sketches
        self.sinq_awq_scales = sinq_awq_scales or {}

    def is_skipped(self, module: NamedModule) -> bool:
        """Report whether dynamic configuration excludes this module."""

        return self.qcfg.dynamic_get(layer_name=module.full_name) is False

    @staticmethod
    def _uses_direct_pack(
        qcfg: WeightOnlyProcessorConfig,
    ) -> bool:
        """Returns whether the method packs directly from the original dense weights."""

        return qcfg.method in {METHOD.GGUF, METHOD.BITSANDBYTES, METHOD.NF12, METHOD.CPTC}

    def _update_logged_stat(self, module: NamedModule, **fields: str) -> None:
        """Backfills fields the direct packer measures after the row is logged."""

        with self.lock:
            for entry in reversed(self.log):
                if entry.get(PROCESS_LOG_LAYER) == module.layer_index and entry.get(PROCESS_LOG_MODULE) == module.name:
                    entry.update(fields)
                    return

    def quantize_module(
        self,
        module: NamedModule,
        *,
        device: Optional[torch.device] = None,
    ) -> Optional[WeightOnlyProcessorConfig]:
        """Clones per-module config, quantizes weights, and logs the result."""

        resolved_cfg = get_resolved_module_config(module) or self.qcfg.resolve_module_config(module.full_name)
        qcfg_clone = clone_weight_only_config_for_module(
            self.qcfg, module.full_name, resolved_cfg=resolved_cfg,
        )
        if qcfg_clone is None:
            return None
        bind_resolved_module_config(module, resolved_cfg)
        if device is not None:
            qcfg_clone.device = device

        if self._uses_direct_pack(qcfg_clone):
            # The direct packers do no work here: they pack from the original
            # dense weight during finalization. Report that measured duration
            # and backfill it below; a 0.000 placeholder here was the only
            # timing ever written to quant_log.csv (issue #5748).
            duration = 0.0
            avg_loss = "n/a"
            damp_percent = 0.0
            nsamples = 0
        else:
            awq_scale = (
                self.sinq_awq_scales.get(module.full_name)
                if isinstance(qcfg_clone, SINQConfig)
                else None
            )
            task = (
                SINQ(module=module, qcfg=qcfg_clone, awq_scale=awq_scale)
                if isinstance(qcfg_clone, SINQConfig)
                else RTN(module=module, qcfg=qcfg_clone)
            )
            wq, q_scales, q_zeros, q_g_idx, duration, avg_loss, damp_percent, nsamples = task.quantize()
            if getattr(task, "gsq_diagnostics", None) is not None:
                module.state["gsq_diagnostics"] = task.gsq_diagnostics

            module.stream_state_payload_to_cpu(
                {
                    "q_scales": q_scales,
                    "q_zeros": q_zeros,
                    "q_g_idx": q_g_idx,
                },
            )
            del q_scales, q_zeros, q_g_idx
            if isinstance(qcfg_clone, SINQConfig):
                sinq_scale = getattr(task, "sinq_scale", None)
                if sinq_scale is None:
                    raise RuntimeError(
                        f"SINQ quantizer produced no `sinq_scale` for `{module.full_name}`."
                    )
                module.stream_state_payload_to_cpu({"sinq_scale": sinq_scale})
                del sinq_scale

        stat = {
            PROCESS_LOG_NAME: self.name(),
            PROCESS_LOG_LAYER: module.layer_index,
            PROCESS_LOG_MODULE: module.name,
            MODULE_FEATURE_COLUMN: self.module_feature_summary(module),
            DTYPE_SIZE_COLUMN: self.module_dtype_size_summary(module),
            QUANT_LOG_LOSS: avg_loss if isinstance(avg_loss, str) else f"{avg_loss:.10f}",
            QUANT_LOG_NSAMPLES: f"{nsamples}",
            QUANT_LOG_DAMP: f"{damp_percent:.5f}",
            PROCESS_LOG_TIME: f"{duration:.3f}",
            PROCESS_LOG_FWD_TIME: self.formatted_fwd_time(),
            PROCESS_USED_MEMORY: self.device_memory_report(),
            "lifecycle": "weight_only",
        }

        with self.lock:
            self.log.append(stat)
        self.log_new_row(stat)

        if not self._uses_direct_pack(qcfg_clone):
            # The packers recover integer codes from `linear.weight`. When the
            # replay copy is too narrow to hold them (8-bit asymmetric BF16),
            # keep the exact FP32 reconstruction for packing (#5721).
            pack_wq = getattr(task, "pack_weight", None)
            if pack_wq is not None:
                del task.pack_weight
                module.stream_state_payload_to_cpu({"pack_wq": pack_wq})
                del pack_wq
            module.weight.data = wq
        return qcfg_clone

    def _quant_linear_candidates(self, model: BaseQModel, qcfg) -> list:
        """Return the AUTO candidate order for this module's concrete layout.

        ``model.qlinear_kernel`` is selected from the base quant config. A
        per-module ``dynamic`` override can resolve to a different GGUF qtype
        that the selected kernel cannot construct. The load path already tries
        every validated AUTO candidate (``create_quant_layer``); finalization
        must do the same instead of aborting on the first module.
        """

        selected = model.qlinear_kernel
        if qcfg.method != METHOD.GGUF:
            return [selected]
        if getattr(model, "quantize_backend", None) not in (BACKEND.AUTO, BACKEND.AUTO_TRAINABLE):
            # An explicit backend must fail loudly, exactly like the load path.
            return [selected]

        candidates = select_quant_linear(
            bits=qcfg.runtime_bits,
            group_size=qcfg.group_size,
            desc_act=qcfg.desc_act,
            sym=qcfg.sym,
            backend=model.quantize_backend,
            format=resolve_quant_format(qcfg.format, qcfg.method),
            quant_method=qcfg.export_quant_method(),
            pack=True,
            device=normalize_device(qcfg.device),
            pack_dtype=qcfg.pack_dtype,
            multi_select=True,
            adapter=qcfg.adapter,
        )
        return [selected, *(cls for cls in candidates if cls is not selected)]

    def submodule_finalize(
        self,
        module: NamedModule,
        model: BaseQModel,
        *,
        qcfg: Optional[WeightOnlyProcessorConfig] = None,
        **kwargs,
    ):
        """Creates and packs the final quantized module into the model graph."""

        active_qcfg = qcfg or self.qcfg
        if not self._uses_direct_pack(active_qcfg):
            module.stream_sync()
            with self.lock:
                q_zeros = module.state.pop("q_zeros").clone()
                q_scales = module.state.pop("q_scales").clone()
                q_g_idx = module.state.pop("q_g_idx").clone()
                sinq_scale = (
                    module.state.pop("sinq_scale", None)
                    if isinstance(active_qcfg, SINQConfig)
                    else None
                )

            assert q_zeros.device == CPU
            assert q_scales.device == CPU
            assert q_g_idx.device == CPU
            if sinq_scale is not None:
                assert sinq_scale.device == CPU

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        # Exact FP32 reconstruction kept by the quantizer when the replay copy
        # cannot round-trip the packing codes (#5721).
        pack_wq = module.state.pop("pack_wq", None)
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        parent_key = getattr(module, "full_name", getattr(module, "name", None))
        original_layer = layers.get(module.full_name)
        timer = getattr(model, "quant_region_timer", None)

        # Build and pack the kernel off-model and publish it only once packing
        # has returned. Installing the empty kernel first left a projection
        # without its packed buffers in the tree when a Ctrl-C or an exception
        # landed in `pack_module`, and every later forward then raised
        # `AttributeError` (issue #5089).
        create_start = time.perf_counter() if timer is not None else None
        linear_cls = model.qlinear_kernel
        last_error = None
        for candidate in self._quant_linear_candidates(model, active_qcfg):
            try:
                with parent_module_lock(parent_key):
                    qmodule = self.build_quant_module(
                        module, model, candidate, qcfg=active_qcfg, init_kwargs=active_qcfg.quant_linear_init_kwargs()
                    )
            except NotImplementedError as error:
                # A validated kernel can still refuse the module's concrete
                # layout. Retry the next AUTO candidate instead of aborting.
                last_error = error
                continue
            linear_cls = candidate
            break
        else:
            if last_error is not None:
                raise last_error
            raise ValueError(f"No compatible quant linear was found for module `{module.full_name}`.")
        if timer is not None and create_start is not None:
            timer.record("submodule_finalize_create", time.perf_counter() - create_start, source=module_label)
        if qmodule is None:
            # The resolved config excluded this module from quantization.
            return

        qmodules = (
            {module.full_name: qmodule}
            if isinstance(qmodule, (linear_cls, TorchQuantEmbeddings))
            else {}
        )

        if self._uses_direct_pack(active_qcfg):
            pack_start = time.perf_counter()
            # Finalization keeps the checkpoint on CPU while CPTC encodes on
            # the concrete device assigned to this module.
            pack_kwargs = {"device": active_qcfg.device} if active_qcfg.method == METHOD.CPTC else {}
            if self.cptc_hessian_sketches is not None:
                pack_kwargs["sketch"] = self.cptc_hessian_sketches[module.full_name]
            with log_time_block("module.pack_original", logger=log, module_name=module_label):
                with parent_module_lock(parent_key):
                    qmodule = qmodules[module.full_name]
                    qmodule.pack_original(
                        linear=original_layer,
                        scales=None,
                        zeros=None,
                        g_idx=None,
                        smooth=active_qcfg.smooth,
                        **pack_kwargs,
                    )
            if self.cptc_hessian_sketches is not None:
                self.cptc_hessian_sketches.pop(module.full_name)
            pack_elapsed = time.perf_counter() - pack_start
            if timer is not None:
                timer.record(
                    "submodule_finalize_pack",
                    pack_elapsed,
                    source=f"{module_label} [module.pack_original]",
                )
            # This row was logged before the packer ran, so publish the measured
            # pack duration where the writer reads it (issue #5748).
            self._update_logged_stat(module, **{PROCESS_LOG_TIME: f"{pack_elapsed:.3f}"})

            if self.measure_weight_error:
                diagnostic_start = time.perf_counter()
                reference_weight = qmodule._weight_to_matrix(original_layer).detach()
                dequant_weight = qmodule.effective_weight()
                # GGUF exposes [in, out]. The other direct packers use [out, in].
                if active_qcfg.method == METHOD.GGUF:
                    dequant_weight = dequant_weight.T
                mean_abs_err = _mean_abs_error(reference_weight, dequant_weight)
                del reference_weight, dequant_weight
                if timer is not None:
                    timer.record(
                        "submodule_finalize_weight_error",
                        time.perf_counter() - diagnostic_start,
                        source=f"{module_label} [weight_error]",
                    )
                self._update_logged_stat(module, **{QUANT_LOG_LOSS: f"{active_qcfg.method.value}: {mean_abs_err:.7f}"})
            module.state.pop("tp_pad_info", None)
            module.state.pop("quant_source_module", None)
            self.publish_quant_module(module, model, qmodule)
            return

        pack_start = time.perf_counter() if timer is not None else None
        with log_time_block("pack", logger=log, module_name=module_label):
            with parent_module_lock(parent_key):
                if pack_wq is not None:
                    # Pack from the exact reconstruction, not the narrowed
                    # replay copy, so the stored codes match the quantizer's.
                    layers[module.full_name].weight.data = pack_wq
                packer_label = pack_module(
                    name=module.full_name,
                    qModules=qmodules,
                    q_scales=q_scales,
                    q_zeros=q_zeros,
                    q_g_idx=q_g_idx,
                    layers=layers,
                    quant_linear_cls=linear_cls,
                    lock=self.lock,
                    quantize_config=active_qcfg,
                    device=module.state.get("quant_device"),
                    q_scales_extra=sinq_scale,
                )
        if timer is not None and pack_start is not None:
            timer.record(
                "submodule_finalize_pack",
                time.perf_counter() - pack_start,
                source=f"{module_label} [{packer_label or 'module.pack_original'}]",
            )

        del q_scales, q_zeros, q_g_idx
        module.state.pop("tp_pad_info", None)
        module.state.pop("quant_source_module", None)
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        """Marks the model quantized and runs shared processor finalization."""

        model.quantized = True
        super().finalize(model=model, **kwargs)

    def name(self) -> str:
        """Returns the method-specific processor label used in logs."""

        if self.qcfg.method == METHOD.GGUF:
            return "weight_only_gguf"
        if self.qcfg.method == METHOD.BITSANDBYTES:
            return "weight_only_bitsandbytes"
        if self.qcfg.method == METHOD.NF12:
            return "weight_only_nf12"
        if self.qcfg.method == METHOD.CPTC:
            return "weight_only_cptc"
        if self.qcfg.method == METHOD.SINQ:
            return "weight_only_sinq"
        return "weight_only_rtn"

__all__ = ["WeightOnlyProcessor"]
