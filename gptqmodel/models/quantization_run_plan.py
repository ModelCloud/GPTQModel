# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Immutable choices for one quantization run after backend preflight."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from typing import Optional

from ..quantization.config import (
    FORMAT,
    METHOD,
    QUANTIZE_BLACK_LIST,
    BaseQuantizeConfig,
    native_correction_requested,
)
from ..utils.backend import BACKEND, normalize_backend


class ProcessorStep(str, Enum):
    NATIVE = "native"
    PREPROCESSOR = "preprocessor"
    GPTQ = "gptq"
    QESC = "qesc"
    G2PTQ = "g2ptq"
    QQQ = "qqq"
    TWLA = "twla"
    VPTQ = "vptq"
    TETRA = "tetra"
    AQLM = "aqlm"
    LLVQ = "llvq"
    FITQ = "fitq"
    CDQUANT = "cdquant"
    RPTQ = "rptq"
    KRONQ = "kronq"
    OWQ = "owq"
    MIXLLM = "mixllm"
    QUIK = "quik"
    SQUEEZELLM = "squeezellm"
    RECAST = "recast"
    AFFINEQUANT = "affinequant"
    FLATQUANT = "flatquant"
    DUQUANT = "duquant"
    GPTVQ = "gptvq"
    AAAC = "aaac"
    SPQR = "spqr"
    SLIM_LLM = "slim_llm"
    TESSERAQ = "tesseraq"
    MACAQ = "macaq"
    NVFP4 = "nvfp4"
    AWQ = "awq"
    PARO = "paro"
    OMNIQUANT = "omniquant"
    EXL3 = "exl3"
    WEIGHT_ONLY = "weight_only"
    EORA = "eora"


_CALIBRATED_PRIMARY = {
    METHOD.GPTQ: ProcessorStep.GPTQ,
    # ADMM-Q shares the GPTQ calibration processor and swaps only the
    # per-module weight solver.
    METHOD.ADMMQ: ProcessorStep.GPTQ,
    # QuantEase likewise reuses GPTQ capture, packing and checkpoint layout.
    METHOD.QUANTEASE: ProcessorStep.GPTQ,
    # SignRound likewise reuses GPTQ capture, packing and checkpoint layout.
    METHOD.SIGNROUND: ProcessorStep.GPTQ,
    METHOD.VQROUND: ProcessorStep.GPTQ,
    # OSTQuant fuses its transformations before the GPTQ calibration loop and
    # then shares the GPTQ processor unchanged.
    METHOD.OSTQUANT: ProcessorStep.GPTQ,
    METHOD.QESC: ProcessorStep.QESC,
    METHOD.TSGO: ProcessorStep.GPTQ,
    METHOD.TESSERAQ: ProcessorStep.TESSERAQ,
    METHOD.QQQ: ProcessorStep.QQQ,
    METHOD.TWLA: ProcessorStep.TWLA,
    METHOD.VPTQ: ProcessorStep.VPTQ,
    METHOD.TETRA: ProcessorStep.TETRA,
    METHOD.AQLM: ProcessorStep.AQLM,
    METHOD.LLVQ: ProcessorStep.LLVQ,
    METHOD.FITQ: ProcessorStep.FITQ,
    METHOD.CDQUANT: ProcessorStep.CDQUANT,
    METHOD.RPTQ: ProcessorStep.RPTQ,
    METHOD.KRONQ: ProcessorStep.KRONQ,
    METHOD.OWQ: ProcessorStep.OWQ,
    METHOD.MIXLLM: ProcessorStep.MIXLLM,
    METHOD.QUIK: ProcessorStep.QUIK,
    METHOD.SQUEEZELLM: ProcessorStep.SQUEEZELLM,
    METHOD.RECAST: ProcessorStep.RECAST,
    METHOD.AFFINEQUANT: ProcessorStep.AFFINEQUANT,
    METHOD.FLATQUANT: ProcessorStep.FLATQUANT,
    METHOD.DUQUANT: ProcessorStep.DUQUANT,
    METHOD.GPTVQ: ProcessorStep.GPTVQ,
    METHOD.AAAC: ProcessorStep.AAAC,
    METHOD.SPQR: ProcessorStep.SPQR,
    METHOD.SLIM_LLM: ProcessorStep.SLIM_LLM,
    METHOD.MACAQ: ProcessorStep.MACAQ,
    METHOD.NVFP4: ProcessorStep.NVFP4,
    METHOD.AWQ: ProcessorStep.AWQ,
    METHOD.PARO: ProcessorStep.PARO,
    METHOD.OMNIQUANT: ProcessorStep.OMNIQUANT,
    METHOD.EXL3: ProcessorStep.EXL3,
}
# Declared checkpoint role per processor step. The values mirror each processor
# class's `lifecycle.checkpointing`; `test_checkpoint_roles_match_processor_lifecycles`
# keeps them in sync. Admission itself is decided by one shared predicate in
# `looper.loop_processor`, so preflight and the adapter cannot disagree.
_CHECKPOINT_ROLE_BY_STEP = {
    ProcessorStep.GPTQ: "primary",
    ProcessorStep.QESC: "primary",
    ProcessorStep.G2PTQ: "primary",
    ProcessorStep.QQQ: "primary",
    ProcessorStep.TWLA: "primary",
    ProcessorStep.TETRA: "primary",
    ProcessorStep.AQLM: "primary",
    ProcessorStep.LLVQ: "primary",
    ProcessorStep.FITQ: "primary",
    ProcessorStep.CDQUANT: "primary",
    ProcessorStep.RPTQ: "primary",
    ProcessorStep.KRONQ: "primary",
    ProcessorStep.OWQ: "primary",
    ProcessorStep.MIXLLM: "primary",
    ProcessorStep.QUIK: "primary",
    ProcessorStep.AWQ: "primary",
    ProcessorStep.PARO: "primary",
    ProcessorStep.MACAQ: "primary",
    ProcessorStep.NVFP4: "primary",
    ProcessorStep.EXL3: "primary",
    ProcessorStep.WEIGHT_ONLY: "primary",
    ProcessorStep.EORA: "secondary",
}
_PROCESSOR_TYPES = {
    ProcessorStep.NATIVE: ("native_processor", "NativeProcessor"),
    ProcessorStep.PREPROCESSOR: ("module_preprocessor", "ModulePreProcessor"),
    ProcessorStep.GPTQ: ("gptq_processor", "GPTQProcessor"),
    ProcessorStep.QESC: ("qesc_processor", "QESCProcessor"),
    ProcessorStep.G2PTQ: ("g2ptq_processor", "G2PTQProcessor"),
    ProcessorStep.QQQ: ("qqq_processor", "QQQProcessor"),
    ProcessorStep.TWLA: ("twla_processor", "TwlaProcessor"),
    ProcessorStep.VPTQ: ("vptq_processor", "VPTQProcessor"),
    ProcessorStep.TETRA: ("tetra_processor", "TetraProcessor"),
    ProcessorStep.AQLM: ("aqlm_processor", "AQLMProcessor"),
    ProcessorStep.LLVQ: ("llvq_processor", "LLVQProcessor"),
    ProcessorStep.FITQ: ("fitq_processor", "FITQProcessor"),
    ProcessorStep.CDQUANT: ("cdquant_processor", "CDQuantProcessor"),
    ProcessorStep.RPTQ: ("rptq_processor", "RPTQProcessor"),
    ProcessorStep.KRONQ: ("kronq_processor", "KronQProcessor"),
    ProcessorStep.OWQ: ("owq_processor", "OWQProcessor"),
    ProcessorStep.MIXLLM: ("mixllm_processor", "MixLLMProcessor"),
    ProcessorStep.QUIK: ("quik_processor", "QuikProcessor"),
    ProcessorStep.SQUEEZELLM: ("squeezellm_processor", "SqueezeLLMProcessor"),
    ProcessorStep.RECAST: ("recast_processor", "ReCastProcessor"),
    ProcessorStep.AFFINEQUANT: ("affinequant_processor", "AffineQuantProcessor"),
    ProcessorStep.FLATQUANT: ("flatquant_processor", "FlatQuantProcessor"),
    ProcessorStep.DUQUANT: ("duquant_processor", "DuQuantProcessor"),
    ProcessorStep.GPTVQ: ("gptvq_processor", "GPTVQProcessor"),
    ProcessorStep.AAAC: ("aaac_processor", "AAACProcessor"),
    ProcessorStep.SPQR: ("spqr_processor", "SpQRProcessor"),
    ProcessorStep.SLIM_LLM: ("slim_llm_processor", "SlimLLMProcessor"),
    ProcessorStep.TESSERAQ: ("tesseraq_processor", "TesseraQProcessor"),
    ProcessorStep.MACAQ: ("macaq_processor", "MacaqProcessor"),
    ProcessorStep.NVFP4: ("nvfp4_processor", "NVFP4Processor"),
    ProcessorStep.AWQ: ("awq_processor", "AWQProcessor"),
    ProcessorStep.PARO: ("paro_processor", "ParoProcessor"),
    ProcessorStep.OMNIQUANT: ("omniquant_processor", "OmniQuantProcessor"),
    ProcessorStep.EXL3: ("exllamav3_processor", "EXL3Processor"),
    ProcessorStep.WEIGHT_ONLY: ("weight_only_processor", "WeightOnlyProcessor"),
    ProcessorStep.EORA: ("eora_processor", "EoraProcessor"),
}


def processor_class(step: ProcessorStep):
    """Load only the selected processor, preserving optional method imports."""
    module_name, class_name = _PROCESSOR_TYPES[step]
    return getattr(import_module(f"..looper.{module_name}", package=__package__), class_name)


def _backend_name(backend) -> Optional[str]:
    """Render a diagnostic backend without assuming the caller passed an enum."""
    if backend is None:
        return None
    if isinstance(backend, BACKEND):
        return backend.value
    return str(backend)


@dataclass(frozen=True)
class QuantizationRunPlan:
    """One resolved method, format, backend pair, and ordered processor chain.

    ``pack_backend`` selects the quantized kernel. ``loop_backend`` is the
    caller's backend after method-aware normalization, with AUTO preserved.
    """

    method: METHOD
    export_method: METHOD
    format: FORMAT
    pack_backend: Optional[BACKEND]
    loop_backend: Optional[BACKEND]
    batch_size: int
    weight_only: bool
    processors: tuple[ProcessorStep, ...]

    @classmethod
    def build(
        cls,
        config: BaseQuantizeConfig,
        *,
        format_code: FORMAT,
        pack_backend: Optional[BACKEND],
        loop_backend: Optional[BACKEND],
        batch_size: int,
        needs_lora: bool,
    ) -> "QuantizationRunPlan":
        # Inference-only formats declare no packing lifecycle. Refuse them here
        # as well as in `BaseQModel.quantize` so a caller that builds a plan
        # directly cannot get a weight-only chain with no implementation behind
        # it. Both entry points use one message.
        if config.method in QUANTIZE_BLACK_LIST:
            raise ValueError(
                f"Unsupported quantization operation for quant method: {config.method}"
            )

        has_gptaq = getattr(config, "gptaq", None) is not None
        has_qronos = getattr(config, "qronos", None) is not None
        has_foem = getattr(config, "foem", None) is not None
        has_rescomp = getattr(config, "rescomp", None) is not None
        has_g2ptq = getattr(config, "g2ptq", None) is not None
        has_jointq = getattr(config, "jointq", None) is not None
        weight_only = getattr(config, "uses_weight_only_lifecycle", lambda: False)()

        if weight_only:
            if needs_lora:
                raise NotImplementedError("Weight-only quantization does not support adapter/EoRA generation.")
            if has_gptaq:
                raise NotImplementedError("Weight-only quantization does not support GPTAQ/native activation capture.")
            if has_qronos:
                raise NotImplementedError("Weight-only quantization does not support Qronos/native activation capture.")
            if has_foem:
                raise NotImplementedError("Weight-only quantization does not support FOEM/native activation capture.")
            if has_rescomp:
                raise NotImplementedError("Weight-only quantization does not support ResComp/native activation capture.")
            if has_g2ptq:
                raise NotImplementedError(
                    "Weight-only quantization does not support G2PTQ block-wise gradient capture."
                )
            if has_jointq:
                raise NotImplementedError("Weight-only quantization does not support JointQ/native activation capture.")
            steps = (ProcessorStep.WEIGHT_ONLY,)
        else:
            if config.method == METHOD.EXL3:
                if needs_lora:
                    raise NotImplementedError("EXL3 quantization does not support adapter/EoRA generation.")
                if has_gptaq:
                    raise NotImplementedError("EXL3 quantization does not support GPTAQ/native activation capture.")
                if has_qronos:
                    raise NotImplementedError("EXL3 quantization does not support Qronos/native activation capture.")
                if has_foem:
                    raise NotImplementedError("EXL3 quantization does not support FOEM/native activation capture.")
                if has_rescomp:
                    raise NotImplementedError("EXL3 quantization does not support ResComp/native activation capture.")
                if has_g2ptq:
                    raise NotImplementedError(
                        "EXL3 quantization does not support G2PTQ block-wise gradient capture."
                    )
                if has_jointq:
                    raise NotImplementedError("EXL3 quantization does not support JointQ/native activation capture.")
            try:
                primary = _CALIBRATED_PRIMARY[config.method]
            except KeyError as exc:
                raise ValueError(f"No calibrated processor for {config.method}") from exc
            if has_g2ptq:
                if config.method is not METHOD.GPTQ:
                    raise NotImplementedError(
                        f"{config.method} quantization does not support G2PTQ block-wise gradient capture."
                    )
                primary = ProcessorStep.G2PTQ

            steps_list = []
            if native_correction_requested(config):
                steps_list.append(ProcessorStep.NATIVE)
            if getattr(config, "preprocessors", None):
                steps_list.append(ProcessorStep.PREPROCESSOR)
            steps_list.append(primary)
            if needs_lora:
                steps_list.append(ProcessorStep.EORA)
            steps = tuple(steps_list)

        export_method = getattr(config, "export_quant_method", lambda: config.method)()
        return cls(
            method=config.method,
            export_method=export_method,
            format=format_code,
            pack_backend=pack_backend,
            # Store the normalized backend so diagnostics and downstream
            # consumers see the same typed value. AUTO stays AUTO.
            loop_backend=normalize_backend(loop_backend, quant_method=export_method),
            batch_size=batch_size,
            weight_only=weight_only,
            processors=steps,
        )

    @property
    def checkpoint_supported(self) -> bool:
        from ..looper.loop_processor import (
            CheckpointSupport,
            checkpoint_chain_supported,
        )

        if self.method in (METHOD.OSTQUANT, METHOD.QESC, METHOD.TSGO, METHOD.VQROUND, METHOD.TESSERAQ):
            # These methods need quantization state beyond the layer checkpoint.
            return False
        roles = tuple(
            CheckpointSupport(
                _CHECKPOINT_ROLE_BY_STEP.get(step, CheckpointSupport.UNSUPPORTED.value)
            )
            for step in self.processors
        )
        return checkpoint_chain_supported(roles)

    def describe(self) -> dict[str, object]:
        """Return the resolved choices without exposing mutable runtime objects."""
        return {
            "method": self.method.value,
            "export_method": self.export_method.value,
            "format": self.format.value,
            "pack_backend": _backend_name(self.pack_backend),
            "loop_backend": _backend_name(self.loop_backend),
            "batch_size": self.batch_size,
            "weight_only": self.weight_only,
            "processors": [step.value for step in self.processors],
            "checkpoint_supported": self.checkpoint_supported,
        }
