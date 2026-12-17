# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Defusing consumes package-owned checkpoint mappings, never framework imports.

``model_registry.MODEL_CONFIG`` keeps package-owned class paths as strings for
patch matching; those strings are data, not imports.
"""

import ast
import importlib
from pathlib import Path

from gptqmodel_torch.defusing.model_registry import (
    MODEL_CONFIG,
    PATCH,
    normalize_module_class_path,
)


_ALLOWED_TRANSFORMERS_IMPORTS = {}


def _transformers_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "transformers" or alias.name.startswith("transformers."):
                    yield node.lineno, alias.name
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == "transformers" or node.module.startswith("transformers."))
        ):
            yield node.lineno, node.module


def test_defusing_package_does_not_import_transformers():
    root = Path("gptqmodel_torch/defusing")
    offenders = []
    allowed = set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        for lineno, module in _transformers_imports(path):
            key = (relative, module)
            if key in _ALLOWED_TRANSFORMERS_IMPORTS:
                allowed.add(key)
                continue
            offenders.append(f"{path}:{lineno} {module}")
    assert offenders == []
    stale = sorted(
        f"{path} {module}"
        for path, module in _ALLOWED_TRANSFORMERS_IMPORTS
        if (path, module) not in allowed
    )
    assert stale == [], f"Remove stale defusing import allowlist entries: {stale}"


def test_model_registry_class_paths_resolve_to_package_classes():
    class_paths = set()
    for config in MODEL_CONFIG.values():
        for spec in config.get(PATCH.EXPERTS_DEFUSE, ()):
            class_paths.add(spec["module_class"])
        for original, _ in config.get(PATCH.REPLACE_MODULE, ()):
            class_paths.add(original)

    assert class_paths
    for class_path in sorted(class_paths):
        assert class_path.startswith("gptqmodel.models.ports."), class_path
        module_name, _, class_name = class_path.rpartition(".")
        module = importlib.import_module(module_name)
        assert getattr(module, class_name, None) is not None, class_path


def test_module_class_path_normalization_accepts_legacy_framework_paths():
    assert normalize_module_class_path(
        "transformers.models.mixtral.modeling_mixtral.MixtralSparseMoeBlock"
    ) == "gptqmodel.models.ports.native.mixtral.modeling_mixtral.MixtralSparseMoeBlock"
    assert normalize_module_class_path(
        "transformers.models.diffusion_gemma.modeling_diffusion_gemma.DiffusionGemmaTextExperts"
    ) == "gptqmodel.models.ports.native.gemma4.modeling_gemma4.Gemma4TextExperts"
    assert normalize_module_class_path(
        "transformers.models.inkling2_loop.modeling_inkling2_loop.Inkling2LoopExperts"
    ) == "gptqmodel.models.ports.inkling2_loop.experts.Inkling2LoopExperts"
    assert normalize_module_class_path(
        "transformers.models.jetmoe.modeling_jetmoe.JetMoeParallelExperts"
    ) == "gptqmodel.models.ports.jetmoe.JetMoeExpertLinear"
    assert normalize_module_class_path(
        "transformers.models.phi4_multimodal.modeling_phi4_multimodal."
        "Phi4MultimodalAudioMLP"
    ) == (
        "gptqmodel.models.ports.native.phi4_multimodal.audio_encoder."
        "Phi4MultimodalAudioMLP"
    )
    assert normalize_module_class_path(
        "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe."
        "Qwen3OmniMoeThinkerTextSparseMoeBlock"
    ) == "gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock"
    assert normalize_module_class_path(
        "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe."
        "Qwen3OmniMoeTalkerTextSparseMoeBlock"
    ) == "gptqmodel.models.ports.native._qwen_hybrid.HybridMoE"
    assert normalize_module_class_path("SomeClass") == "SomeClass"


def test_experts_defuse_matching_accepts_legacy_runtime_class_path():
    from gptqmodel_torch.defusing.modeling.moe_experts_interface import (
        _matching_experts_defuse_spec,
    )

    class AfmoeExperts:
        pass

    AfmoeExperts.__module__ = "transformers.models.afmoe.modeling_afmoe"
    spec = {
        "module_class": "gptqmodel.models.ports.native.afmoe.modeling_afmoe.AfmoeExperts",
        "forward_impl": "linear_loop",
    }
    assert _matching_experts_defuse_spec(AfmoeExperts(), [spec]) is spec
