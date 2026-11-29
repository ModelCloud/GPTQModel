# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.nn import Module

from ..adapter.adapter import Lora
from ..eora.eora import (
    eora_compute_lora,
    eora_process_input,
    module_weight_residual,
)
from ..looper.loop_processor import (
    DTYPE_SIZE_COLUMN,
    MODULE_FEATURE_COLUMN,
    CheckpointSupport,
    ForwardConfig,
    InlineConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
    ProcessorStages,
    install_moe_padding_zero_hook,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..models.writer import (
    PROCESS_LOG_FWD_TIME,
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    PROCESS_LOG_NAME,
    PROCESS_LOG_TIME,
    PROCESS_USED_MEMORY,
)
from ..quantization.config import CalibrationConfig, QuantizeConfig
from ..utils.device import get_device
from ..utils.logger import setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU, DEVICE_0, DEVICE_1, memory_stats_for_device


log = setup_logger()


class EoraProcessor(LoopProcessor):
    """Builds LoRA-style error adapters from dequantization residuals and activations."""

    inline = InlineConfig(
        producer=frozenset({"gptq", "gptaq", "foem"}),
        stage=ProcessorStages.POST_QUANTIZE,
        forward_hooks=True,
        # EoRA derives ``w - wq`` itself; producers publish only weights.
        consumes=("wq", "w"),
        produces=("adapter",),
    )

    # EoRA rows describe adapter fitting time, not quantization loss/samples/damp.
    owns_quant_log = False

    lifecycle = ProcessorLifecycleConfig(
        # EoRA runs after quantization: its forward consumes the quantized module
        # in the model tree, not a freshly packed copy of the dense source.
        forward=ForwardConfig(allow_auto_dtype_cast=False),
        checkpointing=CheckpointSupport.SECONDARY,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        forward: Optional[ForwardConfig] = None,
    ):
        """Initializes EoRA processing and per-module segment accumulation state."""

        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )

        # Track raw per-module X^T X sums keyed by device. Contributions stay
        # local until one final normalization by the total token count.
        self._segment_accumulators: Dict[str, Dict[torch.device, Dict[str, Any]]] = {}
        self._module_target_devices: Dict[str, torch.device] = {}

        # Increase the dynamo cache size limit, default of 8 is too low
        if torch._dynamo.config.cache_size_limit < 64:
            torch._dynamo.config.cache_size_limit = 64

        # needed by eora
        # torch._dynamo.config.capture_scalar_outputs = True

        #self.eora_compute_lora = torch_compile(eora_compute_lora)
        #self.eora_process_input = torch_compile(eora_process_input)

        self.eora_compute_lora = eora_compute_lora
        self.eora_process_input = eora_process_input

    def continuation_state_dict(self):
        state = super().continuation_state_dict()
        # Explicit schema: never pickle adapter instances or runtime kernels.
        state["results"] = {
            name: {
                "rank": adapter.rank,
                "path": adapter.path,
                "lora_A": adapter.lora_A,
                "lora_B": adapter.lora_B,
            }
            for name, adapter in state["results"].items()
        }
        return state

    def load_continuation_state_dict(self, state):
        restored = dict(state)
        restored["results"] = {
            name: Lora(**spec) for name, spec in state["results"].items()
        }
        super().load_continuation_state_dict(restored)

    def set_calibration_dataset(self, calibration_dataset):
        """Stores the calibration dataset because EoRA depends on batch counts."""

        self.calibration_dataset = calibration_dataset
        self.num_batches = len(calibration_dataset)

    def adopt_previous_calibration(self, previous: LoopProcessor) -> None:
        """Reuses the previous processor's dataset and input cache."""

        self.set_calibration_dataset(previous.calibration_dataset)
        # If calibration_dataset is None or Empty, the input_cache of the previous processor is used.
        self.receive_input_cache(previous.inputs_cache)

    def on_named_module_created(self, named_module: NamedModule) -> None:
        named_module.state["wq"] = self.quantized_weights[named_module.full_name]

    def preprocess(self, module: NamedModule, **kwargs):
        """Clones adapter config, applies rank overrides, and initializes accumulators."""

        # entire module is skipped
        if self.qcfg.dynamic_get(layer_name=module.full_name) is False:
            module.adapter_cfg = None # hack
            return

        adapter_cfg = copy.deepcopy(self.qcfg.adapter)

        # dynamic override of adapter.rank
        adapter_cfg.rank = self.qcfg.dynamic_get(
                module.full_name,
                key="adapter",
                sub_key="rank",
                default=adapter_cfg.rank)

        # hack store property inside module
        module.adapter_cfg = adapter_cfg

        target_device = get_device(module.module)
        if target_device.type == "meta":
            target_device = torch.device("cpu")

        self._module_target_devices[module.name] = torch.device(target_device)
        self._segment_accumulators[module.name] = {}

        return

    def is_skipped(self, module: NamedModule) -> bool:
        """Reports whether EoRA was disabled for this module by dynamic config."""

        # dynamic override removed eora processing for this module
        return getattr(module, "adapter_cfg", None) in [None, {}]

    def can_fuse_with(self, producer) -> bool:
        """Only fuse when both processors prepared the same calibration data.

        A separate ``adapter_calibration_dataset`` produces a different
        ``CalibrationConfig.dataset``, so identity is the precise test.
        """

        calibration = getattr(self, "calibration", None)
        producer_calibration = getattr(producer, "calibration", None)
        if calibration is None or producer_calibration is None:
            return False
        dataset = getattr(calibration, "dataset", None)
        return dataset is not None and dataset is getattr(
            producer_calibration, "dataset", None
        )

    def on_inline_source_replaced(self, module: NamedModule) -> None:
        """Refresh placement without discarding collected statistics.

        The producer may replace the wrapped module after the calibration
        forward (AUTO_NF12 restoration, for example). Re-running ``preprocess``
        here would clear ``_segment_accumulators`` for a module whose segments
        are already captured.
        """

        target_device = get_device(module.module)
        if target_device.type == "meta":
            target_device = torch.device("cpu")
        self._module_target_devices[module.name] = torch.device(target_device)

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Returns the forward hook that accumulates EoRA activation statistics."""

        def tmp(module, input: Tuple[torch.Tensor, ...], output: torch.Tensor):
            """Processes one batch of inputs into an EoRA contribution segment."""

            # The mask wrapper only masks `[B, S, H]` captures. A flattened
            # `[B*S, H]` full grid (an all-expert MoE bypass or a shared expert
            # that receives `hidden_states.view(-1, H)`) reached this hook with
            # its padding, and with any excluded attention sinks, still in it:
            # both the covariance and the token count were wrong (#5719). Route
            # it through the same calibration-row filter QQQ, MACaQ and EXL3
            # use. Natively routed rows keep their count and are handled by
            # `register_moe_root_capture_hook` instead.
            rows = self.calibration_rows(input[0])

            _, contribution, token_count = self.eora_process_input(
                input=(rows,),
                name=name,
                sample_size=self.num_batches,
                # AUTO_NF12 forwards a packed wrapper that has no `weight`
                # attribute; its buffers still identify the execution device.
                device=get_device(module),
            )

            self._accumulate_eora_contribution(
                name=name,
                contribution=contribution,
                token_count=token_count,
            )
        return tmp

    def register_moe_root_capture_hook(
        self,
        moe_block: Module,
        moe_block_name: str,
        handles: List[Any],
    ) -> bool:
        """Zero calibration padding rows on the MoE block input.

        Routed experts are called on the rows their router selected, so the row
        count is unrelated to the calibration keep mask and the padding cannot be
        filtered in their hooks. Zeroing the padded rows of the MoE input makes
        them reach every expert as an all-zero row, which adds nothing to that
        expert's ``X^T X`` (#5719).

        EoRA keeps the mask wrapper active for `[B, S, H]` captures, so unlike
        GPTQ it does not need ``preserve_batch_keep_mask`` to gate this.
        """

        del moe_block_name
        return install_moe_padding_zero_hook(self, moe_block, handles)

    def _accumulate_eora_contribution(
        self,
        *,
        name: str,
        contribution: torch.Tensor,
        token_count: int,
    ) -> None:
        """Adds one raw EoRA covariance contribution to the per-device accumulator."""

        if token_count <= 0:
            return

        contribution = contribution.detach()
        device = torch.device(contribution.device)

        with self.lock:
            accumulators = self._segment_accumulators.setdefault(name, {})
            record = accumulators.get(device)

            if record is None:
                record = {
                    "total": contribution,
                    "token_count": int(token_count),
                }
                accumulators[device] = record
                return

            total = record["total"]
            if total.device != contribution.device:
                total = total.to(device=contribution.device)

            total.add_(contribution)

            record["total"] = total
            record["token_count"] += int(token_count)

            del contribution

    def _finalize_eigen_scaling_matrix(self, name: str) -> torch.Tensor:
        """Merges accumulated EoRA segments into the final scaling matrix."""

        with self.lock:
            segments = self._segment_accumulators.pop(name, {})
            target_device = self._module_target_devices.pop(name, None)

        if not segments:
            raise RuntimeError(
                f"EoRA statistics for module '{name}' were not collected before processing."
            )

        if target_device is None:
            first_total = next(iter(segments.values()))["total"]
            target_device = torch.device(first_total.device)

        total = None
        token_count = 0
        for record in segments.values():
            contribution = record["total"]
            if contribution.device != target_device:
                contribution = contribution.to(device=target_device, dtype=torch.float32)
            if total is None:
                total = contribution.clone()
            else:
                total.add_(contribution)
            token_count += int(record["token_count"])

        if total is None or token_count <= 0:
            raise RuntimeError(f"EoRA statistics for module '{name}' contain no activation tokens.")

        total.div_(float(token_count))
        return total

    def _resolve_residual(self, module, wq, *, scope, target_device) -> torch.Tensor:
        """Derive the FP32 ``w - wq`` residual this processor consumes.

        Producers publish the weights they own; EoRA owns the subtraction. A
        producer that still precomputes ``w_wq_diff`` keeps working through the
        fallback branch.
        """

        if scope is not None:
            return module_weight_residual(
                scope.get("w"),
                wq,
                packed_source=scope.try_get("w_packed_source"),
            ).to(dtype=torch.float32, device=target_device)

        if "w" in module.state:
            source = module.state.pop("w").to(device=target_device)
            packed_source = module.state.pop("auto_dtype_cast_packed_source", None)
            try:
                return module_weight_residual(
                    source,
                    wq.to(device=target_device),
                    packed_source=packed_source,
                ).to(dtype=torch.float32)
            finally:
                if packed_source is not None:
                    from ..utils.auto_dtype_cast import release_packed_source_storage

                    release_packed_source_storage(packed_source)

        return module.state.pop("w_wq_diff").to(
            dtype=torch.float32,
            device=target_device,
        )

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
        scope=None,
    ):
        """Computes and installs the LoRA correction for one quantized module."""

        assert isinstance(module.adapter_cfg, Lora)

        self.draw_progress(f"EoRA: Processing {module.name} ({module.module_dtype}) in layer")

        start = time.time()

        eigen_scaling_diag_matrix = self._finalize_eigen_scaling_matrix(module.name)

        tp_info = module.state.get("tp_pad_info")
        pad_cols = 0
        original_cols = module.weight.data.shape[1]
        if isinstance(tp_info, dict):
            pad_cols = int(tp_info.get("pad_cols", 0) or 0)
            original_cols = int(tp_info.get("original_columns", original_cols))

        target_device = module.weight.data.device

        wq: torch.Tensor = (
            scope.get("wq") if scope is not None else module.state["wq"]
        )
        w_wq_delta = self._resolve_residual(
            module,
            wq,
            scope=scope,
            target_device=target_device,
        )

        if pad_cols:
            valid_cols = original_cols + pad_cols
            w_wq_delta = w_wq_delta[:, :valid_cols]

        if pad_cols:
            wq = wq[:, :valid_cols]

        # print(f"types: w = `{w.dtype}`, device = `{w.device}`, wq = `{wq.dtype}`,  device = `{wq.device}`")
        assert w_wq_delta.dtype == torch.float32, f"w_wq_delta dtype: {w_wq_delta.dtype}"

        # log.info(f"EoRA: module native dtype = `{module_native_dtype}")
        A, B = self.eora_compute_lora(
            w_wq_delta=w_wq_delta,
            name=module.name,
            eigen_scaling_diag_matrix=eigen_scaling_diag_matrix,
            rank=module.adapter_cfg.rank,
            dtype=module.module_dtype,
            device=module.weight.data.device,
        )

        del eigen_scaling_diag_matrix

        wq_trim = wq[:, :original_cols] if pad_cols else wq

        if scope is not None:
            # Fused: the packer consumes the pre-correction weight and the
            # adapter is applied at inference. Installing the corrected dense
            # weight here would change later subsets' activations, so we keep
            # the exact unfused schedule.
            module.state.update({
                "wq": move_to(wq_trim, device=CPU),
            })
        else:
            wq_device = wq.to(device=target_device, dtype=module.module_dtype)
            # wq with A/B applied
            computed_wq = (wq_device + (B @ A)).to(dtype=wq.dtype, device=target_device)
            computed_wq_trim = (
                computed_wq[:, :original_cols] if pad_cols else computed_wq
            )

            assert computed_wq.dtype in (torch.float16, torch.bfloat16)

            module.state.update({
                "wq": move_to(wq_trim, device=CPU),
            })
            # override module weight with computed weight with B@A delta
            module.weight.data = computed_wq_trim.to(dtype=module.weight.data.dtype, device=target_device)

            del wq_device, computed_wq

        # for assert weight
        # module.state.update({
        #     "wq_ab": move_to(computed_wq.to(dtype=module.weight.data.dtype), device=CPU),
        # })

        # lowrank_dict[f'{layer_name}.lora_A.weight'] = A.cpu().to(dtype=torch.float16)
        # lowrank_dict[f'{layer_name}.lora_B.weight'] = B.cpu().to(dtype=torch.float16)

        duration = time.time() - start
        with self.lock:
            self.durations.append(duration)
            self.module_names.append(f"layer-{module.layer_index}-{module.name}")

        stats_0 = memory_stats_for_device(DEVICE_0)
        peak_active_0 = stats_0.get("active_bytes.all.peak", 0) / 1024 ** 2

        if DEVICE_1 != DEVICE_0:
            stats_1 = memory_stats_for_device(DEVICE_1)
            peak_active_1 = stats_1.get("active_bytes.all.peak", 0) / 1024 ** 2

            max_memory = f"{peak_active_0:.2f}MB, {peak_active_1:.2f}MB"
        else:
            max_memory = f"{peak_active_0:.2f}MB"

        stat = {
            PROCESS_LOG_NAME: self.name(),
            PROCESS_LOG_LAYER: module.layer_index,
            PROCESS_LOG_MODULE: module.name,
            MODULE_FEATURE_COLUMN: self.module_feature_summary(module),
            DTYPE_SIZE_COLUMN: self.module_dtype_size_summary(module),
            PROCESS_LOG_TIME: f"{duration:.3f}",
            PROCESS_LOG_FWD_TIME: self.formatted_fwd_time(),
            PROCESS_USED_MEMORY: max_memory,
        }

        if self.qcfg.dynamic is not None:
            stat["dynamic"] = self.qcfg.dynamic_get(layer_name=module.full_name)

        with self.lock:
            self.log.append(stat)

        # log.info(stat)
        self.log_new_row(stat)

        eora = Lora(
                rank=module.adapter_cfg.rank,
                lora_A=move_to(A.to(dtype=module.module_dtype), device=CPU),
                lora_B=move_to(B.to(dtype=module.module_dtype), device=CPU),
            )

        module.state.update({
            "adapter": eora
        })

        module.state.pop("tp_pad_info", None)

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Stores the finalized adapter object in the processor result map."""

        # logger.info(f"Quantizing module END: {name}, {gptq[name].shape()}")
        adapter = module.state.pop("adapter", None)
        if adapter is not None:
            self.result_save(module.full_name, adapter)

    def finalize(self, model: BaseQModel, **kwargs):
        """Releases accumulators and attaches the collected adapters to the model."""

        del self._segment_accumulators
        del self._module_target_devices

        # Store the generated adapters on the model for its lifetime: every
        # `save()` exports this same adapter, and the writer no longer deletes
        # the only copy after the first export (#5354).
        model.lora_results = self.results()

        super().finalize(model=model, **kwargs)

    def verify_calibration_dataset(self, processor_index: int) -> bool:
        """Requires calibration on the first EoRA stage and reuses later caches thereafter."""

        if self.calibration_dataset is None:
            if processor_index == 0:
                raise ValueError("EoraProcessor's calibration_dataset must be provided.")
            else:
                return False
        return True

    def name(self) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "eora"
