# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

from torch import nn

from gptqmodel_torch.expert_storage import DefusionBinding, ExpertStorageTraits

from .model_registry import (
    MODEL_CONFIG,
    PATCH,
    get_checkpoint_conversion_mapping,
    normalize_module_class_path,
)
from .modeling.model_patches import apply_model_patches
from .modeling.update_module import update_module


def _has_prebuilt_replacements(model: nn.Module, model_type: str) -> bool:
    """Detect models that were already instantiated with registry-backed replacements."""
    replacement_paths = MODEL_CONFIG.get(model_type, {}).get(PATCH.REPLACE_MODULE, [])
    replacement_class_paths = {
        normalize_module_class_path(custom_path) for _, custom_path in replacement_paths
    }
    if not replacement_class_paths:
        return False

    for module in model.modules():
        class_path = normalize_module_class_path(
            f"{module.__class__.__module__}.{module.__class__.__name__}"
        )
        if class_path in replacement_class_paths:
            return True

    return False


def check_model_compatibility(model: nn.Module) -> bool:
    """Recognize declared expert banks even inside unregistered composite models."""
    if getattr(getattr(model, "config", None), "model_type", None) in MODEL_CONFIG:
        return True
    return any(
        isinstance(getattr(bank, "expert_storage", None), ExpertStorageTraits)
        or isinstance(getattr(bank, "defusion_binding", None), DefusionBinding)
        for bank in model.modules()
    )


def convert_model(
        model: nn.Module,
        cleanup_original: bool = False,
        max_layers: int | None = None,
        filter: list[str] | None = None,
) -> bool:
    """Convert one loaded model in place from fused experts to defused modules."""
    if max_layers is not None and max_layers < 1:
        raise ValueError("max_layers must be >= 1 when provided")

    if not check_model_compatibility(model):
        return False

    apply_model_patches(model, max_layers=max_layers, filter_rules=filter)

    # Full models patched at construction time already contain the defused
    # replacement modules, but standalone experts from those model types can
    # still use runtime tensor defusion.
    if _has_prebuilt_replacements(model, getattr(getattr(model, "config", None), "model_type", None)):
        return False

    # Perform runtime defusing of fused projections
    # Split already-loaded fused modules (e.g., gate_up_proj/down) into
    # independent expert layers: gate / up / down
    update_module(
        model,
        cleanup_original=cleanup_original,
        max_layers=max_layers,
        filter_rules=filter,
    )

    return True

__all__ = ["convert_model", "get_checkpoint_conversion_mapping"]
