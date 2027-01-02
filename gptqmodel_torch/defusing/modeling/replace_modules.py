# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

# Adapted from intel/auto-round
# at https://github.com/intel/auto-round/blob/main/auto_round/modeling/fused_moe/replace_modules.py

import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict

import torch
from logbar import LogBar

from gptqmodel_torch.defusing import DEBUG_ON
from gptqmodel_torch.defusing.utils.common import (
    compile_module_name_filter,
    is_within_max_layers,
    matches_module_name_filter,
)
from gptqmodel_torch.expert_storage import DefusionBinding


logger = LogBar(__name__)


def materialize_model(model: torch.nn.Module) -> None:
    """Materialize any deferred replacement weights attached to ``model``."""

    def _materialize_module(module: torch.nn.Module) -> None:
        if isinstance(module, ReplacementModuleBase):
            module.materialize_weights()

    # materialize all .children() and self
    model.apply(_materialize_module)

    # check if any module on meta device remains
    found_meta = False
    for name, param in model.named_parameters():
        if param.device.type == "meta":
            logger.warn(f"Parameter {name} is still on meta device after materialization.")
            found_meta = True

    for name, buffer in model.named_buffers():
        if buffer.device.type == "meta":
            logger.warn(f"Buffer {name} is still on meta device after materialization.")
            found_meta = True

    if not found_meta:
        if DEBUG_ON: logger.debug("All parameters and buffers have been materialized from meta device.")
    release_original_module_(model)


def release_original_module_(model: torch.nn.Module) -> None:
    """Drop references to original fused modules after replacement is complete."""

    def _clear_source_module(module: torch.nn.Module) -> None:
        if isinstance(module, ReplacementModuleBase):
            module.release_original_module()

    model.apply(_clear_source_module)


class ReplacementModuleBase(ABC, torch.nn.Module):
    """Base class for deferred calibration wrappers with tracked original weights."""

    def __init__(self, original: torch.nn.Module):
        super().__init__()
        self._original_module = original
        self._tracker_name = str(id(self))
        _global_tracker.register_replacement(
            name=self._tracker_name,
            original_class=original.__class__.__name__,
            replacement=self,
        )
        self._materialized = False

    @classmethod
    @abstractmethod
    def from_original(
            cls,
            original: torch.nn.Module,
            config,
    ) -> "ReplacementModuleBase":
        """Create replacement module from original module."""
        pass

    def materialize_weights(self):
        """Materialize weights if needed."""
        if not self._materialized:
            self._materialize_weights()
            self.post_process_materialization()

    def _materialize_weights(self) -> None:
        """Materialize weights from the original module.

        Subclasses should override this method to implement
        weight materialization logic.
        """
        pass

    def release_original_module(self) -> None:
        """Release reference to the original module to free memory."""
        self._original_module = None
        _global_tracker.release_original(self)

    def _get_original_module(self) -> torch.nn.Module:
        """Get the original module associated with this replacement."""
        if self._original_module is None:
            raise RuntimeError("Original module has already been released.")
        return self._original_module

    def post_process_materialization(self) -> None:
        """Mark the replacement module as materialized."""
        self._materialized = True
        self.release_original_module()


def _log_first_moe_block(model: torch.nn.Module, label: str) -> None:
    """Log the first experts module found in the model for debugging."""
    for name, module in model.named_modules():
        if (name.endswith(".experts")
                and "_original_module" not in name): # FIXME `_original_module` will be moved to a different location in the future; a temporary check has been added.
            logger.info(f"Experts ({label}) [{name}] ({module.__class__.__name__}):\n{module}")
            return


def _handle_moe_modules(model: torch.nn.Module, filter_rules=None, *, max_layers=None) -> list[str]:
    """Handle fused expert weights using package-owned PyTorch linears."""
    from .moe_experts_interface import prepare_model_for_moe_quantization

    unfused = prepare_model_for_moe_quantization(model, filter_rules=filter_rules, max_layers=max_layers)
    if unfused:
        logger.info(f"Prepared {len(unfused)} MOE modules for quantization")
    return unfused


def apply_replacements(
        model: torch.nn.Module,
        auto_detect_moe: bool = True,
        max_layers: int | None = None,
        filter_rules=None,
) -> torch.nn.Module:
    """
    Function to apply module replacements to a model.

    This scans all modules in the model and replaces any registered modules with their
    replacement equivalents. Non-permanent modules are tracked for later restoration.

    The model is modified in-place, so the same model object should be used.

    Args:
        model: The model to apply module replacement to (modified in-place).
        auto_detect_moe: If True, automatically detect and handle fused MOE modules
            backed by 3-D expert tensors. Default is True.
        max_layers: If provided, only replace modules under ``layers.<idx>``
            where ``idx < max_layers``.
        filter_rules: Optional regex rules selecting which candidate module paths
            are allowed to be defused. Negative rules take priority over positive ones.

    Returns:
        The model with modules replaced.
    """
    _log_first_moe_block(model, "before replacement")

    # Run the generic MoE tensor defusion pass first so models with supported
    # fused experts can stay on their upstream module structure.
    if auto_detect_moe:
        _handle_moe_modules(model, filter_rules=filter_rules, max_layers=max_layers)

    # Fall back to replacement modules for any models that still need a custom
    # structural wrapper after the generic experts pass.
    _apply_custom_replacements(model, max_layers=max_layers, filter_rules=filter_rules)

    _log_first_moe_block(model, "after replacement")

    return model


def _apply_custom_replacements(
        model: torch.nn.Module,
        max_layers: int | None = None,
        filter_rules=None,
) -> list:
    """Construct declared replacements, skipping descendants of already replaced parents."""
    allowed = compile_module_name_filter(filter_rules)
    replaced = []
    for name, module in list(model.named_modules()):
        binding = getattr(module, "defusion_binding", None)
        if not name or not isinstance(binding, DefusionBinding):
            continue
        if not is_within_max_layers(name, max_layers) or not matches_module_name_filter(name, allowed):
            continue
        if any(name.startswith(parent + ".") for parent, _ in replaced):
            continue
        replacement = binding.build(module, model.config)
        parameter = next(module.parameters(), None)
        if parameter is not None and parameter.is_floating_point():
            replacement.to(dtype=parameter.dtype)
        model.set_submodule(name, replacement)
        replaced.append((name, type(replacement)))
    return replaced


@dataclass
class ReplacedModuleInfo:
    original_module_class: str
    replacement_module_class: str
    replacement_module_ref: "weakref.ReferenceType[ReplacementModuleBase]"


class ModuleReplacementTracker:
    """Tracker to maintain metadata for replacement modules.

    This is a singleton class - only one instance can exist.
    """

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModuleReplacementTracker, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        # Only initialize once
        if ModuleReplacementTracker._initialized:
            return

        # Map from replacement module id to tracker name
        self._replacement_to_name: Dict[int, str] = {}
        # Map from module name to ReplacedModuleInfo
        self._name_to_info: Dict[str, ReplacedModuleInfo] = {}

        ModuleReplacementTracker._initialized = True

    @classmethod
    def get_instance(cls) -> "ModuleReplacementTracker":
        """Get the singleton instance of the tracker."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register_replacement(
            self,
            name: str,
            original_class: str,
            replacement: ReplacementModuleBase,
    ) -> None:
        """Register a module replacement."""
        replacement_id = id(replacement)
        self._replacement_to_name[replacement_id] = name
        self._name_to_info[name] = ReplacedModuleInfo(
            original_module_class=original_class,
            replacement_module_class=replacement.__class__.__name__,
            replacement_module_ref=weakref.ref(replacement),
        )
        if DEBUG_ON: logger.debug(f"Registered replacement for module: {name}")

    def get_original(self, replacement: ReplacementModuleBase) -> torch.nn.Module | None:
        """Get the original module for a given replacement module."""
        return replacement._original_module

    def get_info_by_name(self, name: str) -> ReplacedModuleInfo | None:
        """Get replacement info by module name."""
        info = self._name_to_info.get(name)
        if info is None:
            return None
        if info.replacement_module_ref() is None:
            del self._name_to_info[name]
            return None
        return info

    def release_original(self, replacement: ReplacementModuleBase) -> None:
        """Release the original module associated with a replacement module."""
        replacement_id = id(replacement)
        name = self._replacement_to_name.pop(replacement_id, None)
        if name is not None:
            info = self._name_to_info.get(name)
            if info is not None:
                replacement_ref = info.replacement_module_ref()
                if replacement_ref is None or replacement_ref is replacement:
                    del self._name_to_info[name]
            if DEBUG_ON: logger.debug(f"Released original module for replacement {replacement_id}")

    def release_all_originals(self) -> None:
        """Release all tracked original modules."""
        count = 0
        for info in self._name_to_info.values():
            replacement = info.replacement_module_ref()
            if replacement is not None and replacement._original_module is not None:
                replacement._original_module = None
                count += 1

        self._replacement_to_name.clear()
        self._name_to_info.clear()
        if count > 0:
            if DEBUG_ON: logger.debug(f"Released {count} original modules from tracker")

    def clear(self) -> None:
        """Clear all tracked information."""
        self._replacement_to_name.clear()
        self._name_to_info.clear()
        if DEBUG_ON: logger.debug("Cleared module replacement tracker")


_global_tracker = ModuleReplacementTracker()
