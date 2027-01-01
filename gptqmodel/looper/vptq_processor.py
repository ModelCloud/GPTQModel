# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
from typing import Callable, Dict, Optional, Tuple

import torch
from torch.nn import Module

from gptqmodel_torch.conv1d import is_conv1d

from ..looper.loop_processor import (
    CalibrationTypes,
    ForwardConfig,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..looper.shared_input import SharedInputCaptureProcessor
from ..models import BaseQModel
from ..nn_modules.qlinear.vptq_torch import VPTQLinear
from ..quantization.config import FORMAT, METHOD, CalibrationConfig, QuantizeConfig
from ..quantization.vptq import VPTQ
from ..utils.backend import BACKEND
from ..utils.fallback import normalize_fallback
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import move_to
from ..utils.torch import CPU
from ..utils.vptq import vptq_weight_is_finite


log = setup_logger()


class VPTQProcessor(SharedInputCaptureProcessor):
    """Captures activations and quantizes modules with the VPTQ workflow.

    The calibration forward passes feed the same Hessian accumulator used by
    GPTQ, but VPTQ turns the Hessian into codebook-driven vector quantization
    instead of scalar weight rounding. No pre-computed `hessian_path` is
    required: Hessians are always built from the calibration data.
    """

    lifecycle = ProcessorLifecycleConfig(
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
    ):
        """Initializes VPTQ processing and optional weight-delta tracking."""

        if calibration is not None and calibration.has_attn_sink_exclusion:
            # Dropping the sink rows from the VPTQ Hessian made wikitext-2 PPL
            # 4.5-4.7x worse on Llama-3.2-1B and Llama-3.2-1B-Instruct, so
            # refuse instead of producing a much worse checkpoint.
            raise ValueError(
                "VPTQ does not support `SinkTokenPolicy.exclude`; leave it False."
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
        """Rejects dataset replacement because VPTQ capture is fixed at construction."""

        raise NotImplementedError("VPTQProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        """Builds the per-module VPTQ task after applying dynamic overrides."""

        del kwargs

        # entire module is skipped
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)

        qcfg_clone = copy.deepcopy(self.qcfg)

        tmp = VPTQ(module=module, qcfg=qcfg_clone)

        # A per-module `dynamic` fallback override outranks the processor-level
        # fallback, so it is merged as the value rather than as the default.
        tmp.fallback = normalize_fallback(
            resolved_cfg.get("fallback", None),
            normalize_fallback(fallback, qcfg_clone.fallback),
        )
        tmp.expected_nsamples = getattr(self, "total_calibration_tokens", None)

        self.tasks[module.name] = tmp

    def is_skipped(self, module: NamedModule) -> bool:
        """Reports whether preprocessing omitted this module from VPTQ work."""

        t = self.tasks.get(module.name, False)
        return t == False  # noqa: E712

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Returns the forward hook that feeds captured batches into the VPTQ task."""

        if self.shared_input_leader(name) is not None:
            def skip(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                """Follower of a shared-input group: the leader collects this Hessian."""

                del inp, out
            return skip

        def tmp(_, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            """Records one activation batch for the module Hessian."""

            q = self.tasks[name]
            q.add_batch(self.calibration_rows(inp[0].data), out.data)
        return tmp

    @staticmethod
    def _result_to_cpu(result):
        """Moves every tensor of a `VPTQQuantResult` to host memory."""

        def to_cpu(value):
            if isinstance(value, dict):
                return {key: to_cpu(item) for key, item in value.items()}
            if isinstance(value, torch.Tensor):
                return move_to(value, device=CPU)
            return value

        result.centroids = to_cpu(result.centroids)
        result.indices = to_cpu(result.indices)
        result.res_centroids = to_cpu(result.res_centroids)
        result.res_indices = to_cpu(result.res_indices)
        result.weight_scale = to_cpu(result.weight_scale)
        result.weight_bias = to_cpu(result.weight_bias)
        result.perm = to_cpu(result.perm)
        result.quantized_weight = to_cpu(result.quantized_weight)
        return result

    @staticmethod
    def _replay_weight(module: NamedModule, weight: torch.Tensor) -> torch.Tensor:
        """Restore the quantized weight to the live module's native layout."""

        if is_conv1d(module.module):
            # VPTQ stores `(out_features, in_features)`; `Conv1D`
            # keeps the transposed `(in_features, out_features)` layout.
            return weight.t()
        return weight

    @staticmethod
    def _w_wq_diff(source: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` EoRA consumes with one FP32 plane.

        The previous expression widened both operands before subtracting,
        keeping two extra full-weight FP32 temporaries alive alongside the
        result. Subtracting the reconstructed weight in place keeps the same
        FP32 rounding (the narrow operand converts exactly) and leaves only
        the retained diff plane.
        """

        # ``copy=True`` keeps a source already stored as FP32 from aliasing
        # the destination, so the in-place subtraction never mutates the live
        # weight parameter.
        diff = source.to(dtype=torch.float32, copy=True)
        diff.sub_(quantized)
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
        """Runs VPTQ quantization for one module and stores the pack-ready result."""

        del device, subset, previous_subset, subset_index, subset_total

        base_title = f"Quantizing {module.name} in layer"
        self.draw_progress(base_title)

        q = self.tasks[module.name]
        try:
            result, duration, avg_loss = q.quantize()
            nsamples = q.nsamples
        finally:
            q.free()

        wq = result.quantized_weight
        replay_wq = self._replay_weight(module, wq)
        if wq is not None and not vptq_weight_is_finite(wq):
            raise ValueError(
                f"VPTQProcessor `{module.full_name}`: `quantized_weight` contains non-finite values."
            )
        if self.calculate_w_wq_diff:
            w_wq_diff = self._w_wq_diff(module.weight.data, replay_wq)
        else:
            w_wq_diff = None

        # The live module keeps the reconstructed weight in `module.weight`.
        # Copying the same dense matrix into the pack payload only duplicates
        # host memory until finalization; the codebooks and indices still move.
        result.quantized_weight = None

        # The packed codebooks/indices are small relative to the weight matrix,
        # so a direct host copy is cheaper than a pinned staging round trip.
        result = self._result_to_cpu(result)

        with self.lock:
            module.state["vptq_result"] = result
            if self.calculate_w_wq_diff:
                module.state["w_wq_diff"] = w_wq_diff
                # EoRA rematerializes the dense module before consuming this.
                module.state["wq"] = replay_wq.detach().to(device=CPU, copy=True)

        self.record_stat_row(
            module, loss=avg_loss, nsamples=nsamples, damp=f"{self.qcfg.percdamp:.5f}", duration=duration
        )

        # single largest deallocation of vram happens here
        module.weight.data = replay_wq

    # submodule_finalized is called in reverse after all next sequential processes are called
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Creates the quantized module and loads the saved VPTQ codebooks into it."""

        del kwargs

        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)
        else:
            module.weight.data = move_to(module.weight.data, device=CPU)

        with self.lock:
            module.state.pop("w", None)
            module.state.pop("w_wq_diff", None)
            result = module.state.pop("vptq_result")

        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        module_label = getattr(module, "full_name", getattr(module, "name", ""))

        qmodule = self.build_quant_module(
            module,
            model,
            VPTQLinear,
            backend=BACKEND.VPTQ_TORCH,
            init_kwargs=self.qcfg.quant_linear_init_kwargs(),
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"VPTQProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block(
            "module.pack",
            logger=log,
            module_name=module_label,
        ):
            qmodule.pack(linear=layers[module.full_name], vptq_result=result)

        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        """Marks the model as VPTQ-quantized and runs shared finalization logic."""

        model.quantized = True
        model.quantize_config.method = METHOD.VPTQ
        model.quantize_config.format = FORMAT.VPTQ

        super().finalize(model=model, **kwargs)

    calibration_dataset_owner = "VPTQProcessor"

    @classmethod
    def name(cls) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "vptq"

    def has_captured_input_ids(self, name: str) -> bool:
        """Reports whether the module saw at least one captured forward batch."""

        return self.tasks[name].fwd_counter > 0
