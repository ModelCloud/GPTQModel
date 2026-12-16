# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cache and generation seams stay interoperable with the framework.

``GenerationMixin._prepare_cache_for_generation`` builds a framework cache and
hands it to ``forward``, and ports reject foreign caches with ``isinstance``.
The cache classes are package-owned in ``runtime.cache`` with a compatibility
metaclass and ``__class__`` adapter so both directions satisfy ``isinstance``.
Until the decode loop is package-owned, ``GenerationMixin`` and
``PagedAttentionCache`` stay framework seams. The generation-mode enum,
cache-implementation constants, logits processors, stopping criteria and
streamers are package-owned in ``runtime.generation_primitives``, and the
generate output dataclasses in ``runtime.generation_outputs``.
"""

import importlib

import pytest
import torch
import transformers
import transformers.cache_utils
import transformers.generation

from gptqmodel.models.ports.runtime import (
    cache,
    generation,
    generation_config,
    generation_outputs,
    generation_primitives,
    paged_attention_cache,
)


CACHE_SOURCE = transformers.cache_utils
GENERATION_SOURCES = {
    "transformers.generation": transformers.generation,
    "transformers.generation.configuration_utils": importlib.import_module(
        "transformers.generation.configuration_utils"
    ),
    "transformers.generation.logits_process": importlib.import_module("transformers.generation.logits_process"),
    "transformers.generation.utils": importlib.import_module("transformers.generation.utils"),
}

PACKAGE_OWNED_GENERATION_CONFIG = (
    "CompileConfig",
    "GenerationConfig",
    "SynthIDTextWatermarkingConfig",
    "WatermarkingConfig",
)


@pytest.mark.parametrize("name", cache.__all__)
def test_cache_exports_are_package_owned_and_framework_compatible(name):
    value = getattr(cache, name)
    assert value is not None
    if isinstance(value, type):
        assert value is not getattr(CACHE_SOURCE, name)
        # Framework instances and subclasses satisfy package cache checks.
        if hasattr(getattr(CACHE_SOURCE, name), "__mro__"):
            assert issubclass(getattr(CACHE_SOURCE, name), value)


_PACKAGE_GENERATION_CONFIG_NAMES = frozenset({
    "CompileConfig",
    "GenerationConfig",
    "SynthIDTextWatermarkingConfig",
    "WatermarkingConfig",
})

_FRAMEWORK_GENERATION_SEAM_NAMES = frozenset({
    "GenerationMixin",
})


@pytest.mark.parametrize("name", generation.__all__)
def test_generation_exports_are_package_owned_or_framework_seams(name):
    if name in generation_primitives.__all__:
        assert getattr(generation, name) is getattr(generation_primitives, name)
        return
    if name in generation_outputs.__all__:
        assert getattr(generation, name) is getattr(generation_outputs, name)
        return
    if name == "ContinuousBatchingConfig":
        assert generation.ContinuousBatchingConfig is not generation_config.ContinuousBatchingConfig
        assert issubclass(
            generation.ContinuousBatchingConfig,
            generation_config.ContinuousBatchingConfig,
        )
        return
    if name in _PACKAGE_GENERATION_CONFIG_NAMES:
        assert getattr(generation, name) is getattr(generation_config, name)
        return
    if name == "PagedAttentionCache":
        assert generation.PagedAttentionCache is paged_attention_cache.PagedAttentionCache
        return
    if name in _FRAMEWORK_GENERATION_SEAM_NAMES:
        expected = None
        for module in GENERATION_SOURCES.values():
            if hasattr(module, name):
                expected = getattr(module, name)
                break
        assert expected is not None, name
        assert getattr(generation, name) is expected
        return
    raise AssertionError(f"unclassified generation export: {name}")


def test_paged_attention_cache_is_package_owned_and_framework_compatible():
    from transformers.generation.continuous_batching.cache import (
        PagedAttentionCache as FrameworkPagedAttentionCache,
    )

    assert generation.PagedAttentionCache is paged_attention_cache.PagedAttentionCache
    assert generation.PagedAttentionCache is not FrameworkPagedAttentionCache
    assert issubclass(FrameworkPagedAttentionCache, generation.PagedAttentionCache)
    assert isinstance(object.__new__(FrameworkPagedAttentionCache), generation.PagedAttentionCache)


def test_generation_mixin_is_the_one_generation_builds_caches_with():
    assert generation.GenerationMixin is transformers.generation.GenerationMixin
    # The mixin's cache factory must produce an instance our seam's Cache accepts.
    assert issubclass(cache.DynamicCache, cache.Cache)
    assert isinstance(transformers.cache_utils.DynamicCache(), cache.DynamicCache)
    assert isinstance(cache.DynamicCache(), transformers.cache_utils.DynamicCache)


def test_owned_generation_mode_matches_framework_values_and_equality():
    framework_mode = transformers.generation.GenerationMode
    assert generation.GenerationMode is generation_primitives.GenerationMode
    assert generation.GenerationMode is not framework_mode
    assert {member.name: member.value for member in generation.GenerationMode} == {
        member.name: member.value for member in framework_mode
    }
    for name in (member.name for member in framework_mode):
        ours = generation.GenerationMode[name]
        theirs = framework_mode[name]
        assert ours == theirs
        assert theirs == ours
        assert ours in (theirs,)
    with pytest.raises(ValueError, match="not a valid GenerationMode"):
        generation.GenerationMode("missing")


def test_owned_cache_implementation_constants_match_framework():
    framework = importlib.import_module("transformers.generation.configuration_utils")
    for name in (
        "STATIC_CACHE_IMPLEMENTATIONS",
        "DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS",
        "ALL_STATIC_CACHE_IMPLEMENTATIONS",
        "ALL_CACHE_IMPLEMENTATIONS",
    ):
        assert getattr(generation, name) == getattr(framework, name), name
        assert getattr(generation, name) is getattr(generation_primitives, name), name


def test_no_port_imports_the_framework_cache_or_generation_directly():
    import subprocess

    result = subprocess.run(
        ["git", "grep", "-lE", "from transformers\\.(cache_utils|generation)", "--", "gptqmodel/models"],
        capture_output=True,
        text=True,
    )
    offenders = [
        line
        for line in result.stdout.splitlines()
        if "models/ports/runtime/cache.py" not in line and "models/ports/runtime/generation.py" not in line
    ]
    assert not offenders, offenders


def test_owned_generate_outputs_match_framework_fields():
    import dataclasses

    import transformers.generation.utils as framework_utils

    pairs = (
        (generation_outputs.GenerateDecoderOnlyOutput, framework_utils.GenerateDecoderOnlyOutput),
        (generation_outputs.GenerateEncoderDecoderOutput, framework_utils.GenerateEncoderDecoderOutput),
        (generation_outputs.GenerateBeamDecoderOnlyOutput, framework_utils.GenerateBeamDecoderOnlyOutput),
        (
            generation_outputs.GenerateBeamEncoderDecoderOutput,
            framework_utils.GenerateBeamEncoderDecoderOutput,
        ),
    )
    for owned, framework in pairs:
        assert [field.name for field in dataclasses.fields(owned)] == [
            field.name for field in dataclasses.fields(framework)
        ]
        sequences = torch.tensor([[1, 2]])
        output = owned(sequences=sequences)
        assert output.sequences is sequences
        assert output["sequences"] is sequences
        assert output.to_tuple() == (sequences,)
