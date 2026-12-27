# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from typing import Dict, Optional

import torch

from ..looper.input_cache import InputCache
from ..looper.loop_processor import (
    ForwardConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear import BaseQuantLinear
from ..quantization.config import CalibrationConfig
from ..utils.logger import setup_logger


log = setup_logger()

class DequantizeProcessor(LoopProcessor):
    """Restores quantized weights to dense tensors for comparison or recovery flows."""

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(required=False, replay_after_process=False)
    )

    def __init__(
        self,
        quantized_modules: Dict[str, BaseQuantLinear],
        forward: Optional[ForwardConfig] = None,
        qcfg=None,
    ):
        """Initializes the processor with the quantized modules to dequantize.

        ``qcfg`` is the checkpoint's quantize config. Supplying it lets the
        processor honor the checkpoint's dynamic ``-:`` exclusions instead of
        asking the quantized-weight map for a module that was never packed.
        """

        super().__init__(
            tokenizer=None,
            qcfg=qcfg,
            calibration=CalibrationConfig(),
            forward=forward,
        )

        self.quantized_modules = quantized_modules

    def set_calibration_dataset(self, calibration_dataset):
        """Disables calibration inputs because dequantization is weight-only."""

        self.calibration_dataset = None
        self.num_batches = 0

    def adopt_previous_calibration(self, previous: LoopProcessor) -> None:
        """Takes an empty dataset and cache: dequantization never forwards."""

        self.set_calibration_dataset([])
        self.receive_input_cache(InputCache([], [], [], []))

    def is_skipped(self, module: NamedModule) -> bool:
        """Report modules the checkpoint's dynamic ``-:`` rules left dense."""

        qcfg = getattr(self, "qcfg", None)
        if qcfg is None:
            return False
        return qcfg.dynamic_get(module.full_name) is False

    @staticmethod
    def _dense_source_weight(module: NamedModule) -> torch.Tensor:
        """Return the dense source weight, decoding a packed AUTO_NF12 module.

        AUTO_NF12 replaces the native linear with a packed wrapper that has no
        ``weight`` attribute. NF12 stores BF16 bit patterns exactly, so the
        decoded matrix is the same source the quantizer saw.
        """

        inner = module.module if isinstance(module, NamedModule) else module
        weight = getattr(inner, "weight", None)
        if torch.is_tensor(weight):
            return weight.data
        dequantize = getattr(inner, "dequantize_weight", None)
        if not callable(dequantize):
            raise TypeError(
                f"DequantizeProcessor: `{module.full_name}` exposes neither a dense "
                "`weight` nor `dequantize_weight()`"
            )
        spec = module.state.get("auto_dtype_cast_source_spec")
        dtype = getattr(spec, "dtype", None) or torch.bfloat16
        runtime_device = getattr(inner, "runtime_device", None)
        device = runtime_device() if callable(runtime_device) else None
        return dequantize(device=device, dtype=dtype)

    # de-quantize weights
    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        """Dequantizes a module, preserving tensor-parallel padding when needed."""

        module_weight = self._dense_source_weight(module)
        device = module_weight.device

        # TODO fix num_itr param..need to calculate this before dequant
        with self.lock:
            m = self.quantized_modules.get(module.full_name)
            if m is None:
                raise KeyError(module.full_name)
            supports_adapter = getattr(m, "supports_model_frame_weight", None)
            if not callable(supports_adapter) or not supports_adapter():
                raise NotImplementedError(
                    f"{type(m).__name__} does not declare a model_frame_weight() contract."
                )
            m.optimize()
        # log.info(f"Dequantize: `{m.name}`")

        # TODO: we can optimize this and dequant + w - wq on cpu
        tp_info = module.state.get("tp_pad_info")
        pad_cols = 0
        if isinstance(tp_info, dict):
            pad_cols = int(tp_info.get("pad_cols", 0) or 0)

        wq = m.model_frame_weight().to(device=device)
        if tuple(wq.shape) != tuple(module_weight.shape):
            raise ValueError(
                f"Dequantized weight for `{module.full_name}` has shape "
                f"{tuple(wq.shape)}, expected {tuple(module_weight.shape)}."
            )
        with self.lock:
            self.quantized_modules.pop(module.full_name, None)
        if pad_cols:
            pad = wq.new_zeros((wq.shape[0], pad_cols))
            wq = torch.cat((wq, pad), dim=1)

        if pad_cols:
            pad = module_weight.new_zeros((module_weight.shape[0], pad_cols))
            module_weight = torch.cat((module_weight, pad), dim=1)

        # diff in float32
        w_wq_diff = module_weight.to(dtype=torch.float32) - wq.to(dtype=torch.float32)

        module.state.update({
            "w_wq_diff": w_wq_diff,
            "wq": wq,
        })

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Drops temporary dequantization tensors after downstream consumers finish."""

        module.state.pop("w", None)  # no need for these weights now
        module.state.pop("wq", None) # no need for these weights now

    def verify_calibration_dataset(self, processor_index: int) -> bool:
        """Reports that no calibration dataset is required for this processor."""

        return False

    def name(self) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "de-quantize"
