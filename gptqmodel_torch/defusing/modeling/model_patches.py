# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

from collections.abc import Callable

from logbar import LogBar

from gptqmodel_torch.defusing import DEBUG_ON
from gptqmodel_torch.defusing.modeling.runtime_defusion import (
    _private_defusing_type,
    patch_dbrx_experts,
    patch_longcat_flash_experts,
    patch_parallel_experts,
    patch_split_gate_up_mlp,
)
from gptqmodel_torch.defusing.utils.common import (
    compile_module_name_filter,
    is_within_max_layers,
    matches_module_name_filter,
)


logger = LogBar(__name__)


_MODEL_PATCH_REGISTRY: dict[str, Callable] = {}

_NATIVE = "gptqmodel.models.ports.native."
_LEGACY_MODEL_PREFIX = "transformers.models."

_GLM_MLP = f"{_NATIVE}glm.modeling_glm.GlmMLP"
_GLM4_MLP = f"{_NATIVE}glm4.modeling_glm4.Glm4MLP"
_GLM4V_TEXT_MLP = f"{_NATIVE}glm4v.modeling_glm4v.Glm4vTextMLP"
_PHI3_MLP = f"{_NATIVE}phi3.modeling_phi3.Phi3MLP"
_PHI4_AUDIO_MLP = f"{_NATIVE}phi4_multimodal.audio_encoder.Phi4MultimodalAudioMLP"
_ZAMBA2_MLP = f"{_NATIVE}zamba2.modeling_zamba2.Zamba2MLP"
_DBRX_EXPERTS = f"{_NATIVE}dbrx.modeling_dbrx.DbrxExperts"
_LONGCAT_FLASH_EXPERTS = f"{_NATIVE}longcat_flash.modeling_longcat_flash.LongcatFlashExperts"
_JETMOE_EXPERTS = "gptqmodel.models.ports.jetmoe.JetMoeExpertLinear"

_LEGACY_GLM_OCR_TEXT_MLP = "transformers.models.glm_ocr.modeling_glm_ocr.GlmOcrTextMLP"
_LEGACY_PHI4_MLP = "transformers.models.phi4_multimodal.modeling_phi4_multimodal.Phi4MultimodalMLP"
_LEGACY_PHI4_AUDIO_MLP = "transformers.models.phi4_multimodal.modeling_phi4_multimodal.Phi4MultimodalAudioMLP"
_LEGACY_JETMOE_PARALLEL_EXPERTS = "transformers.models.jetmoe.modeling_jetmoe.JetMoeParallelExperts"


def _normalize_class_path(class_path: str) -> str:
    """Map legacy Transformers class paths onto package-owned port paths."""
    if class_path.startswith(_LEGACY_MODEL_PREFIX):
        return _NATIVE + class_path[len(_LEGACY_MODEL_PREFIX):]
    return class_path


def register_model_patch(model_type: str):
    """Register a runtime patch that runs on an instantiated model object."""
    def decorator(func: Callable):
        _MODEL_PATCH_REGISTRY[model_type] = func
        return func

    return decorator


@register_model_patch("qwen3_omni_moe")
def patch_qwen3_omni_text_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    """Restore text-only ``forward`` and ``generate`` behavior after class swapping."""
    model_cls = type(model)
    module_name = model_cls.__module__
    if not module_name.startswith(
        (
            f"{_NATIVE}qwen3_omni_moe.",
            "transformers.models.qwen3_omni_moe.",
        )
    ):
        return []

    model_cls = _private_defusing_type(model)
    applied = []
    original_generate = getattr(model_cls, "generate", None)
    if original_generate is not None and not getattr(original_generate, "_defuser_qwen3_omni_text_runtime", False):

        def generate(self, *args, return_audio=None, **kwargs):
            if return_audio is None:
                return_audio = False
            return original_generate(self, *args, return_audio=return_audio, **kwargs)

        generate._defuser_qwen3_omni_text_runtime = True
        model_cls.generate = generate
        applied.append("generate")

    if "forward" not in model_cls.__dict__:
        def forward(self, *args, **kwargs):
            return self.thinker(*args, **kwargs)

        forward._defuser_qwen3_omni_text_runtime = True
        model_cls.forward = forward
        applied.append("forward")

    return applied


def _patch_modules_by_class(
    model,
    patchers: dict[str, Callable],
    *,
    max_layers: int | None = None,
    filter_rules=None,
) -> list[str]:
    module_name_filter = compile_module_name_filter(filter_rules)
    normalized_patchers = {
        _normalize_class_path(class_path): patcher
        for class_path, patcher in patchers.items()
    }
    applied = []
    for name, module in list(model.named_modules()):
        if not is_within_max_layers(name, max_layers):
            continue
        if not matches_module_name_filter(name, module_name_filter):
            continue
        class_path = _normalize_class_path(
            f"{module.__class__.__module__}.{module.__class__.__name__}"
        )
        patcher = normalized_patchers.get(class_path)
        if patcher is None:
            continue
        if patcher(module):
            applied.append(name)
    return applied


def _patch_split_gate_up_mlps(
    model,
    patchers: dict[str, str],
    *,
    max_layers: int | None = None,
    filter_rules=None,
) -> list[str]:
    return _patch_modules_by_class(
        model,
        {
            class_path: (lambda module, variant=variant: patch_split_gate_up_mlp(module, variant=variant))
            for class_path, variant in patchers.items()
        },
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


_STANDARD_SPLIT_GATE_UP_CLASSES = {
    _GLM_MLP: "standard",
    _GLM4_MLP: "standard",
    _GLM4V_TEXT_MLP: "standard",
    _PHI3_MLP: "standard",
    _PHI4_AUDIO_MLP: "phi4_audio",
    _ZAMBA2_MLP: "zamba2",
}


@register_model_patch("glm4v")
def patch_glm4v_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    """Split the dense replacement on the receiving model without altering HF construction."""
    return _patch_split_gate_up_mlps(
        model,
        {_GLM4V_TEXT_MLP: _STANDARD_SPLIT_GATE_UP_CLASSES[_GLM4V_TEXT_MLP]},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("glm")
def patch_glm_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_split_gate_up_mlps(
        model,
        {_GLM_MLP: _STANDARD_SPLIT_GATE_UP_CLASSES[_GLM_MLP]},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("glm4")
def patch_glm4_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_split_gate_up_mlps(
        model,
        {_GLM4_MLP: _STANDARD_SPLIT_GATE_UP_CLASSES[_GLM4_MLP]},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("glm_ocr")
def patch_glm_ocr_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_split_gate_up_mlps(
        model,
        {_LEGACY_GLM_OCR_TEXT_MLP: "standard"},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("phi3")
def patch_phi3_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_split_gate_up_mlps(
        model,
        {_PHI3_MLP: _STANDARD_SPLIT_GATE_UP_CLASSES[_PHI3_MLP]},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("phi4_multimodal")
def patch_phi4_multimodal_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    # The package text decoder keeps its fused Phi3MLP projection; only the
    # audio encoder's MLP is split. Framework models still split their text MLP.
    return _patch_split_gate_up_mlps(
        model,
        {
            _PHI4_AUDIO_MLP: _STANDARD_SPLIT_GATE_UP_CLASSES[_PHI4_AUDIO_MLP],
            _LEGACY_PHI4_AUDIO_MLP: "phi4_audio",
            _LEGACY_PHI4_MLP: "standard",
        },
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("zamba2")
def patch_zamba2_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_split_gate_up_mlps(
        model,
        {_ZAMBA2_MLP: _STANDARD_SPLIT_GATE_UP_CLASSES[_ZAMBA2_MLP]},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("dbrx")
def patch_dbrx_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_modules_by_class(
        model,
        {_DBRX_EXPERTS: patch_dbrx_experts},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


def _patch_parallel_runtime(model, class_paths, *, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_modules_by_class(
        model,
        {class_path: patch_parallel_experts for class_path in class_paths},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("jetmoe")
def patch_jetmoe_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_parallel_runtime(
        model,
        (_JETMOE_EXPERTS, _LEGACY_JETMOE_PARALLEL_EXPERTS),
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


@register_model_patch("longcat_flash")
def patch_longcat_flash_runtime(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    return _patch_modules_by_class(
        model,
        {_LONGCAT_FLASH_EXPERTS: patch_longcat_flash_experts},
        max_layers=max_layers,
        filter_rules=filter_rules,
    )


def apply_model_patches(model, max_layers: int | None = None, filter_rules=None) -> list[str]:
    """Run any registered runtime patch for the instantiated ``model``."""
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    patch = _MODEL_PATCH_REGISTRY.get(model_type)
    if patch is None:
        return []

    applied = patch(model, max_layers=max_layers, filter_rules=filter_rules)
    if applied and DEBUG_ON:
        logger.debug(f"Applied model patches for model_type={model_type}: {', '.join(applied)}")
    return applied
