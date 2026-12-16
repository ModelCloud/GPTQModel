# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep the remaining Transformers dependency surface monotonic.

The repository is removing its Hugging Face Transformers dependency in small
PRs. This inventory pins every remaining ``transformers`` import outside the
vendored native ports so a change cannot quietly add a new one, and so every
removal must update the allowlist in the same commit.
"""

import ast
from pathlib import Path


_ROOTS = ("gptqmodel", "gptqmodel_torch", "gptqmodel_nfx")
_NATIVE_PREFIX = "gptqmodel/models/ports/native/"

_REMAINING_IMPORTS = {
    "gptqmodel/_accelerate_isolation.py": {
        "transformers.generation.utils",
        "transformers.modeling_utils",
        "transformers.utils",
        "transformers.utils.import_utils",
    },
    "gptqmodel/models/base.py": {
        "transformers",
    },
    "gptqmodel/models/loader.py": {
        "transformers.dynamic_module_utils",
    },
    "gptqmodel/models/ports/runtime/cache.py": {
        "transformers.cache_utils",
    },
    "gptqmodel/models/ports/runtime/gguf_quantizer.py": {
        "transformers.quantizers",
        "transformers.quantizers.quantizer_gguf",
    },
    "gptqmodel/models/ports/runtime/configuration.py": {
        "transformers.configuration_utils",
    },
    "gptqmodel/models/ports/runtime/distributed_apply.py": {
        "transformers.distributed.expert_parallel",
        "transformers.distributed.fsdp",
        "transformers.distributed.pipeline_parallel",
        "transformers.distributed.tensor_parallel",
    },
    "gptqmodel/models/ports/runtime/framework.py": {
        "transformers",
    },
    "gptqmodel/models/ports/runtime/generation.py": {
        "transformers.generation",
        "transformers.generation.configuration_utils",
        "transformers.generation.continuous_batching.cache",
        "transformers.generation.utils",
    },
    "gptqmodel/models/ports/runtime/image_processing.py": {
        "transformers.feature_extraction_sequence_utils",
        "transformers.feature_extraction_utils",
        "transformers.image_processing_backends",
        "transformers.image_processing_base",
        "transformers.image_processing_utils",
        "transformers.video_processing_utils",
    },
    "gptqmodel/models/ports/runtime/image_utils.py": {
        "transformers.image_utils",
    },
    "gptqmodel/models/ports/runtime/processing.py": {
        "transformers.feature_extraction_utils",
        "transformers.processing_utils",
    },
    "gptqmodel/models/ports/runtime/tokenization.py": {
        "transformers.tokenization_python",
        "transformers.tokenization_utils_base",
        "transformers.tokenization_utils_tokenizers",
    },
    "gptqmodel/utils/hf.py": {
        "transformers",
        "transformers.initialization",
    },
    "gptqmodel/utils/model_dequant.py": {
        "transformers",
    },
    "gptqmodel/utils/torch.py": {
        "transformers",
    },
    "gptqmodel_torch/tokenization/_framework.py": {
        "transformers",
    },
}


def _transformers_imports():
    found = {}
    for root in _ROOTS:
        for path in sorted(Path(root).rglob("*.py")):
            relative = path.as_posix()
            if relative.startswith(_NATIVE_PREFIX):
                continue
            tree = ast.parse(path.read_text())
            modules = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "transformers" or alias.name.startswith("transformers."):
                            modules.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "transformers" or node.module.startswith("transformers."):
                        modules.add(node.module)
            if modules:
                found[relative] = modules
    return found


def test_transformers_imports_match_the_removal_inventory():
    found = _transformers_imports()
    added = {path: sorted(mods - _REMAINING_IMPORTS.get(path, set())) for path, mods in found.items()}
    added = {path: mods for path, mods in added.items() if mods}
    stale = {
        path: sorted(mods - found.get(path, set()))
        for path, mods in _REMAINING_IMPORTS.items()
        if mods - found.get(path, set())
    }
    assert not added, f"New Transformers imports outside the vendored ports: {added}"
    assert not stale, f"Stale inventory entries; remove them from _REMAINING_IMPORTS: {stale}"


def test_defusing_conversion_mapping_uses_package_transforms():
    from gptqmodel.models.ports.runtime.checkpoint_engine import WeightConverter, WeightRenaming
    from gptqmodel_torch.defusing import get_checkpoint_conversion_mapping

    for model_type in ("mixtral", "glm4v", "qwen2_moe"):
        mapping = get_checkpoint_conversion_mapping(model_type)
        assert mapping
        assert all(isinstance(transform, (WeightConverter, WeightRenaming)) for transform in mapping)
