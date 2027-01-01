# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Optional

import torch
from torch import nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.loop_processor import (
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
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    PROCESS_LOG_TIME,
    PROCESS_USED_MEMORY,
    QUANT_LOG_LOSS,
)
from ..nn_modules.qlinear.torch import TorchQuantEmbeddings
from ..quantization.config import (
    METHOD,
    BitsAndBytesConfig,
    CalibrationConfig,
    CPTCConfig,
    FTQConfig,
    GGUFConfig,
    MDBFConfig,
    NF12Config,
    RTNConfig,
    SINQConfig,
    clone_weight_only_config_for_module,
    resolve_quant_format,
    resolved_module_config_for_clone,
)
from ..quantization.mdbf import MDBFBudgetError, mdbf_rank
from ..quantization.rtn import RTN
from ..quantization.sinq import SINQ
from ..utils.backend import BACKEND
from ..utils.importer import select_quant_linear
from ..utils.logger import log_time_block, setup_logger
from ..utils.looper_helpers import normalize_device_like
from ..utils.model import pack_module
from ..utils.module_locks import parent_module_lock
from .module_coverage import record_runtime_dynamic_exclusion


log = setup_logger()

WeightOnlyProcessorConfig = (
    RTNConfig | SINQConfig | GGUFConfig | BitsAndBytesConfig | NF12Config | CPTCConfig | FTQConfig | MDBFConfig
)


def can_prepack_cptc_on_cpu(qcfg: WeightOnlyProcessorConfig) -> bool:
    """Whether this run or module can submit CPTC jobs to CPU workers."""
    if qcfg.method != METHOD.CPTC:
        return False
    target = normalize_device_like(qcfg.placement.device)
    return target is None or target.type == "cpu"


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
        """Skip explicit exclusions and projections outside MDBF's contract."""
        if self.qcfg.dynamic_get(layer_name=module.full_name) is False:
            return True
        if not isinstance(self.qcfg, MDBFConfig):
            return False

        if isinstance(module.module, (nn.Linear, Conv1D)):
            try:
                mdbf_rank(
                    module.state["out_features"], module.state["in_features"],
                    self.qcfg.target_bits, self.qcfg.envelope_rank, self.qcfg.paths,
                )
            except MDBFBudgetError as error:
                reason = str(error)
            else:
                return False
        else:
            reason = f"{type(module.module).__name__} is outside the affine projection format."

        record_runtime_dynamic_exclusion(self.qcfg, module.full_name, exact=True)
        log.info("MDBF retains %s at its source dtype. %s", module.full_name, reason)
        return True

    @staticmethod
    def _uses_direct_pack(
        qcfg: WeightOnlyProcessorConfig,
    ) -> bool:
        """Returns whether the method packs directly from the original dense weights."""

        return qcfg.method in {METHOD.GGUF, METHOD.BITSANDBYTES, METHOD.NF12, METHOD.CPTC, METHOD.FTQ, METHOD.MDBF}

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
            self.qcfg,
            module.full_name,
            resolved_cfg=resolved_cfg,
            in_features=module.state.get("in_features"),
        )
        if qcfg_clone is None:
            return None
        bind_resolved_module_config(
            module,
            resolved_module_config_for_clone(resolved_cfg, qcfg_clone),
        )
        if device is not None:
            qcfg_clone.placement = dataclasses.replace(qcfg_clone.placement, device=device)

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
            pack_codes = None
            if isinstance(qcfg_clone, SINQConfig):
                pack_codes = task.pack_codes
                sinq_scale = getattr(task, "sinq_scale", None)
                if sinq_scale is None:
                    raise RuntimeError(
                        f"SINQ quantizer produced no `sinq_scale` for `{module.full_name}`."
                    )
                payload = {"sinq_scale": sinq_scale}
                if pack_codes is not None:
                    payload["sinq_codes"] = pack_codes
                module.stream_state_payload_to_cpu(payload)
                del payload
                del sinq_scale

        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp=f"{damp_percent:.5f}",
            duration=duration,
            extra={
                PROCESS_USED_MEMORY: self.device_memory_report(),
                "lifecycle": "weight_only",
            },
            dynamic=False,
            track=False,
        )

        if not self._uses_direct_pack(qcfg_clone):
            # The packers recover integer codes from `linear.weight`. When the
            # replay copy is too narrow to hold them (8-bit asymmetric BF16),
            # keep the exact FP32 reconstruction for packing (#5721).
            pack_wq = getattr(task, "pack_weight", None)
            if pack_wq is not None and pack_codes is None:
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
            device=normalize_device(qcfg.placement.device),
            pack_dtype=qcfg.pack_dtype,
            multi_select=True,
            adapter=qcfg.adapter,
        )
        return [selected, *(cls for cls in candidates if cls is not selected)]

    def _build_finalize_module(
        self,
        module: NamedModule,
        model: BaseQModel,
        active_qcfg: WeightOnlyProcessorConfig,
        parent_key: Optional[str],
    ):
        """Create ``module``'s packed kernel off-model, first compatible candidate wins."""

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
            return qmodule, candidate
        if last_error is not None:
            raise last_error
        raise ValueError(f"No compatible quant linear was found for module `{module.full_name}`.")

    def parallel_prepack(self, tasks, model: BaseQModel) -> int:
        """Encode CPTC direct-pack payloads in worker processes before install.

        Returns the number of modules prepared. ``0`` means the caller must use
        the serial pack path: every non-CPTC method, every non-CPU encode (so
        CUDA/ROCm/NPU behavior is untouched) and every serial/free-threaded
        host keep the existing code path.
        """

        from ..utils.threadx import cpu_pack_workers, cpu_parallel_map

        if cpu_pack_workers() <= 1:
            return 0
        # ``parallel_prepack_layer`` may already have encoded this module for
        # another subset of the same layer; do not encode it twice.
        tasks = [task for task in tasks if "_cptc_prepack" not in getattr(task[0], "state", {})]
        if len(tasks) < 2:
            return 0
        if any(not can_prepack_cptc_on_cpu(active_qcfg) for _, active_qcfg, _ in tasks):
            return 0

        jobs = []
        prepared = []
        try:
            for named, active_qcfg, _target_device in tasks:
                parent_key = named.full_name
                qmodule, linear_cls = self._build_finalize_module(named, model, active_qcfg, parent_key)
                if qmodule is None:
                    return 0
                original_layer = model.model.get_submodule(named.full_name)
                weight = qmodule._weight_to_matrix(original_layer)
                if weight.device.type != "cpu":
                    # GPU encode stays in the serial path so CUDA/ROCm/NPU
                    # behavior is unchanged; worker processes are CPU-only.
                    return 0
                device = weight.device if active_qcfg.placement.device is None else active_qcfg.placement.device
                sketch = None
                if self.cptc_hessian_sketches is not None:
                    sketch = self.cptc_hessian_sketches.get(named.full_name)
                jobs.append(qmodule.pack_job(weight, device=device, sketch=sketch))
                prepared.append((named, qmodule, linear_cls))
        except Exception as error:  # pragma: no cover - defensive: fall back to serial
            log.warn.once("CPTC parallel pack setup failed (%s); using the serial pack path", error)
            return 0

        try:
            # Bound in-flight payloads (weight + Hessian sketch per job) to a
            # couple of worker waves instead of queueing a whole model's worth.
            batch = max(1, cpu_pack_workers())
            results = []
            for start in range(0, len(jobs), 2 * batch):
                results.extend(
                    cpu_parallel_map(_timed_encode_cptc_pack, jobs[start:start + 2 * batch], chunksize=1)
                )
        except Exception as error:  # pragma: no cover - defensive: fall back to serial
            log.warn.once("CPTC parallel pack failed (%s); using the serial pack path", error)
            return 0

        for (named, qmodule, linear_cls), (result, elapsed) in zip(prepared, results, strict=True):
            named.state["_cptc_prepack"] = (qmodule, linear_cls, result, elapsed)
        if self.cptc_hessian_sketches is not None:
            for named, _qmodule, _linear_cls in prepared:
                self.cptc_hessian_sketches.pop(named.full_name, None)
        return len(prepared)

    def parallel_prepack_layer(self, resolve, subsets, model: BaseQModel) -> int:
        """Encode every CPTC projection of one layer in a single pool batch.

        Finalize runs per subset, so a layer whose subsets hold 3, 1, 8 and 4
        modules would otherwise dispatch four small batches and leave most
        workers idle in each. ``resolve`` maps a declared module name to its
        ``NamedModule`` (the looper's resolver, which caches the wrapper).
        """

        from ..utils.threadx import cpu_pack_workers

        if not can_prepack_cptc_on_cpu(self.qcfg) or cpu_pack_workers() <= 1:
            return 0

        tasks = []
        for subset_names in subsets:
            for name in subset_names:
                named = resolve(name)
                if named is None or self.is_skipped(named):
                    continue
                tasks.append((named, self.qcfg, CPU))
        if len(tasks) < 2:
            return 0
        return self.parallel_prepack(tasks, model)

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
                sinq_codes = module.state.pop("sinq_codes", None)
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

        original_layer = model.model.get_submodule(module.full_name)
        # Exact FP32 reconstruction kept by the quantizer when the replay copy
        # cannot round-trip the packing codes (#5721).
        pack_wq = module.state.pop("pack_wq", None)
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        parent_key = getattr(module, "full_name", getattr(module, "name", None))
        timer = getattr(model, "quant_region_timer", None)

        # Build and pack the kernel off-model and publish it only once packing
        # has returned. Installing the empty kernel first left a projection
        # without its packed buffers in the tree when a Ctrl-C or an exception
        # landed in `pack_module`, and every later forward then raised
        # `AttributeError` (issue #5089).
        create_start = time.perf_counter() if timer is not None else None
        # ``parallel_prepack`` may already have built the kernel and encoded the
        # payload in worker processes; reuse both so the encode is not repeated.
        prepacked = module.state.pop("_cptc_prepack", None)
        if prepacked is not None:
            qmodule, linear_cls, pack_result, pack_elapsed = prepacked
        else:
            pack_result = None
            pack_elapsed = None
            qmodule, linear_cls = self._build_finalize_module(module, model, active_qcfg, parent_key)
        if timer is not None and create_start is not None:
            timer.record("submodule_finalize_create", time.perf_counter() - create_start, source=module_label)
        if qmodule is None:
            # The resolved config excluded this module from quantization.
            return

        if not isinstance(qmodule, (linear_cls, TorchQuantEmbeddings)):
            raise TypeError(f"Unexpected packing kernel for `{module.full_name}`: {type(qmodule).__name__}")

        if self._uses_direct_pack(active_qcfg):
            if self.measure_weight_error:
                supports_adapter = getattr(qmodule, "supports_model_frame_weight", None)
                if not callable(supports_adapter) or not supports_adapter():
                    raise NotImplementedError(
                        f"{type(qmodule).__name__} does not declare a model_frame_weight() contract."
                    )
            if pack_result is not None:
                # The encode already ran in a worker process; only the buffer
                # registration and module install remain on this process.
                pack_start = time.perf_counter()
                with log_time_block("module.install_pack_tensors", logger=log, module_name=module_label):
                    with parent_module_lock(parent_key):
                        qmodule.install_pack_tensors(pack_result, original_layer)
                pack_elapsed = float(pack_elapsed or 0.0) + (time.perf_counter() - pack_start)
            else:
                pack_start = time.perf_counter()
                # Finalization keeps the checkpoint on CPU while CPTC encodes on
                # the concrete device assigned to this module.
                pack_kwargs = {"device": active_qcfg.placement.device} if active_qcfg.method in (METHOD.CPTC, METHOD.FTQ, METHOD.MDBF) else {}
                if self.cptc_hessian_sketches is not None:
                    pack_kwargs["sketch"] = self.cptc_hessian_sketches[module.full_name]
                with log_time_block("module.pack_original", logger=log, module_name=module_label):
                    with parent_module_lock(parent_key):
                        qmodule.pack_original(
                            linear=original_layer,
                            scales=None,
                            zeros=None,
                            g_idx=None,
                            smooth=active_qcfg.smooth,
                            **pack_kwargs,
                        )
                if self.cptc_hessian_sketches is not None:
                    self.cptc_hessian_sketches.pop(module.full_name, None)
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
                dequant_weight = qmodule.model_frame_weight()
                if tuple(dequant_weight.shape) != tuple(reference_weight.shape):
                    raise ValueError(
                        f"{type(qmodule).__name__}.model_frame_weight() returned shape "
                        f"{tuple(dequant_weight.shape)}, expected {tuple(reference_weight.shape)}."
                    )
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
                    original_layer.weight.data = pack_wq
                packer_label = pack_module(
                    module=qmodule,
                    layer=original_layer,
                    name=module.full_name,
                    scales=q_scales,
                    zeros=q_zeros,
                    g_idx=q_g_idx,
                    quantization=active_qcfg,
                    device=module.state.get("quant_device"),
                    extra_scales=sinq_scale,
                    codes=sinq_codes,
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
        if self.qcfg.method == METHOD.FTQ:
            return "weight_only_ftq"
        if self.qcfg.method == METHOD.MDBF:
            return "weight_only_mdbf"
        if self.qcfg.method == METHOD.SINQ:
            return "weight_only_sinq"
        return "weight_only_rtn"


def _timed_encode_cptc_pack(job):
    """Worker entry point: encode one CPTC payload and report its duration."""

    from ..nn_modules.qlinear.cptc import encode_cptc_pack

    start = time.perf_counter()
    result = encode_cptc_pack(job)
    return result, time.perf_counter() - start


__all__ = ["WeightOnlyProcessor"]
