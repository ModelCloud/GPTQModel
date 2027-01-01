# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections.abc import MutableMapping
from typing import Dict, Optional

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.checkpoint_modules import is_packed_module
from ..looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.squeezellm import SqueezeLLMLinear
from ..quantization.config import (
    FORMAT,
    METHOD,
    clone_config_for_module,
)
from ..quantization.squeezellm import SqueezeLLM
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU


log = setup_logger()

_SQUEEZELLM_DIFF_CHUNK_VALUES = 1 << 20
_SQUEEZELLM_FISHER_CHECK_VALUES = 1 << 21
_SQUEEZELLM_FISHER_EXACT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class SqueezeLLMProcessor(LoopProcessor):
    """Quantize SqueezeLLM projections using precomputed per-weight Fisher diagonals."""

    task_cls = SqueezeLLM
    linear_cls = SqueezeLLMLinear
    method = METHOD.SQUEEZELLM
    format = FORMAT.SQUEEZELLM
    supports_attn_sink_weight = False

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(required=False, replay_after_process=False),
        calibration=CalibrationTypes.NOT_REQUIRED,
        checkpointing=CheckpointSupport.UNSUPPORTED,
    )

    def __init__(
        self,
        tokenizer,
        qcfg,
        calibration,
        forward=None,
        calculate_w_wq_diff: bool = False,
        *,
        squeezellm_fishers: Optional[MutableMapping[str, torch.Tensor]] = None,
    ):
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )
        self.calculate_w_wq_diff = bool(calculate_w_wq_diff)
        self.avg_losses = []
        if squeezellm_fishers is None:
            self.squeezellm_fishers = {}
        elif isinstance(squeezellm_fishers, dict):
            self.squeezellm_fishers = dict(squeezellm_fishers)
        else:
            self.squeezellm_fishers = squeezellm_fishers

    def is_skipped(self, module: NamedModule) -> bool:
        if self.qcfg.dynamic_get(module.full_name) is False:
            return True
        return not isinstance(module.module, (nn.Linear, Conv1D))

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del fallback, kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        qcfg_clone = clone_config_for_module(
            self.qcfg,
            module.full_name,
            resolved_cfg=resolved_cfg,
        )
        if qcfg_clone is None:
            return
        bind_resolved_module_config(module, resolved_cfg)
        self.qcfg_dynamic = qcfg_clone
        module.state["squeezellm_cfg"] = qcfg_clone

    def _take_fisher(self, module: NamedModule) -> torch.Tensor:
        fisher = self.squeezellm_fishers.pop(module.full_name, None)
        if fisher is None:
            raise RuntimeError(
                f"SqueezeLLM: missing precomputed Fisher diagonal for `{module.full_name}`."
            )
        if not isinstance(fisher, torch.Tensor) or fisher.ndim != 2:
            raise ValueError(
                f"SqueezeLLM: Fisher for `{module.full_name}` must be a 2-D tensor."
            )
        out_features = int(module.state["out_features"])
        in_features = int(module.state["in_features"])
        if tuple(fisher.shape) != (out_features, in_features):
            raise ValueError(
                f"SqueezeLLM: Fisher shape {tuple(fisher.shape)} does not match "
                f"`{module.full_name}` logical weight shape {(out_features, in_features)}."
            )
        rows, columns = int(fisher.shape[0]), int(fisher.shape[1])
        if rows and columns:
            rows_per_chunk = max(1, _SQUEEZELLM_FISHER_CHECK_VALUES // max(1, columns))
            for start in range(0, rows, rows_per_chunk):
                stop = min(start + rows_per_chunk, rows)
                chunk = fisher[start:stop]
                # A finite minimum and maximum bound every value in the chunk:
                # NaN propagates through both reductions, and infinities are
                # caught by the finite checks.  This avoids full-size bool
                # planes from isfinite/<0 masks.
                lo = chunk.amin()
                hi = chunk.amax()
                if (
                    not bool(torch.isfinite(lo))
                    or not bool(torch.isfinite(hi))
                    or bool(lo < 0)
                ):
                    raise ValueError(
                        f"SqueezeLLM: Fisher for `{module.full_name}` must be finite and non-negative."
                    )

        # FP16/BF16 widen to FP32 exactly and the solver already stages its
        # working rows, so keep those dtypes instead of materializing a full
        # FP32 Fisher copy.  Wider inputs retain the old FP32 narrowing.
        if fisher.dtype in _SQUEEZELLM_FISHER_EXACT_DTYPES:
            return fisher
        return fisher.to(dtype=torch.float32, copy=False)

    @staticmethod
    def _result_to_cpu(result):
        result.qweight = move_to(result.qweight, device=CPU)
        result.codebook = move_to(result.codebook, device=CPU)
        result.rows = move_to(result.rows, device=CPU)
        result.cols = move_to(result.cols, device=CPU)
        result.vals = move_to(result.vals, device=CPU)
        result.quantized_weight = None
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor, dtype) -> torch.Tensor:
        source = weight.t() if isinstance(module.module, Conv1D) else weight
        if source.dtype == dtype and source.is_contiguous():
            return source
        # One destination buffer performs the transpose and dtype cast together
        # instead of staging a transposed contiguous copy beside the cast.
        replay = torch.empty(source.shape, dtype=dtype, device=source.device)
        replay.copy_(source)
        return replay

    @staticmethod
    def _w_wq_diff(weight: torch.Tensor, replay_wq: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` difference with bounded row staging."""

        if weight.dtype == torch.float32 and replay_wq.dtype == torch.float32:
            return weight - replay_wq
        rows, columns = int(weight.shape[0]), int(weight.shape[1])
        diff = torch.empty((rows, columns), dtype=torch.float32, device=weight.device)
        rows_per_chunk = max(1, _SQUEEZELLM_DIFF_CHUNK_VALUES // max(1, columns))
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            chunk = diff[start:stop]
            chunk.copy_(weight[start:stop])
            replay_chunk = replay_wq[start:stop]
            if replay_chunk.dtype != torch.float32:
                replay_chunk = replay_chunk.to(dtype=torch.float32)
            chunk.sub_(replay_chunk)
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
        if module.state.get("squeezellm_cfg") is None:
            return

        self.draw_progress(f"Quantizing {module.name} in layer")
        qcfg = module.state.pop("squeezellm_cfg")
        task = self.task_cls(module=module, qcfg=qcfg, fisher=self._take_fisher(module))
        try:
            result, duration, avg_loss = task.quantize()
            nsamples = task.nsamples
        finally:
            task.free()

        replay_wq = self._replay_weight(
            module,
            result.quantized_weight,
            module.module_dtype,
        )
        # The decoded FP32 plane is consumed by the replay cast; release it
        # before staging the EoRA diff when replay owns separate storage.
        result.quantized_weight = None
        if self.calculate_w_wq_diff:
            w_wq_diff = self._w_wq_diff(module.weight.data, replay_wq)
        else:
            w_wq_diff = None

        result = self._result_to_cpu(result)
        with self.lock:
            module.state["squeezellm_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                module.state["wq"] = replay_wq.detach().to(device=CPU, copy=True)
        self.record_stat_row(
            module,
            loss=avg_loss,
            nsamples=nsamples,
            damp="0.00000",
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
            result = module.state.pop("squeezellm_result")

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
                f"SqueezeLLMProcessor: module `{module.full_name}` resolved to an "
                "excluded quant config but still reached packing."
            )
        with log_time_block("module.pack", logger=log, module_name=module_label):
            qmodule.pack(
                linear=layers[module.full_name],
                squeezellm_result=result,
            )
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.SQUEEZELLM
        model.quantize_config.format = FORMAT.SQUEEZELLM
        self.squeezellm_fishers.clear()
        super().finalize(model=model, **kwargs)

    def release_failed_run(self) -> None:
        try:
            self.squeezellm_fishers.clear()
        finally:
            super().release_failed_run()

    @classmethod
    def name(cls) -> str:
        return "squeezellm"

    def has_captured_input_ids(self, name: str) -> bool:
        del name
        return False


__all__ = ["SqueezeLLMProcessor"]
