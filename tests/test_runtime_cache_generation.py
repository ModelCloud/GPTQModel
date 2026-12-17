# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cache and generation seams stay interoperable with the framework.

The cache classes are package-owned in ``runtime.cache`` with a compatibility
metaclass and ``__class__`` adapter so both directions satisfy ``isinstance``.
The decode loop is package-owned in ``runtime.generation_mixin``, with the
shared ``runtime.framework_compat`` metaclass and ``__class__`` adapter that
interoperate with framework ``GenerationMixin`` classes. ``PagedAttentionCache``
is package-owned in ``runtime.paged_attention_cache`` with the same contract.
The generation-mode enum, cache-implementation constants, logits processors,
stopping criteria and streamers are package-owned in
``runtime.generation_primitives``, and the generate output dataclasses in
``runtime.generation_outputs``.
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
    generation_continuous,
    generation_logits,
    generation_mixin,
    generation_outputs,
    generation_primitives,
    generation_stopping,
    paged_attention_cache,
)


CACHE_SOURCE = transformers.cache_utils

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

@pytest.mark.parametrize("name", generation.__all__)
def test_generation_exports_are_package_owned_or_framework_seams(name):
    if name in generation_primitives.__all__:
        assert getattr(generation, name) is getattr(generation_primitives, name)
        return
    if name in generation_outputs.__all__:
        assert getattr(generation, name) is getattr(generation_outputs, name)
        return
    if name in generation_logits.__all__:
        assert getattr(generation, name) is getattr(generation_logits, name)
        return
    if name in generation_stopping.__all__:
        assert getattr(generation, name) is getattr(generation_stopping, name)
        return
    if name == "ContinuousMixin":
        assert generation.ContinuousMixin is generation_continuous.ContinuousMixin
        return
    if name == "ContinuousBatchingConfig":
        assert generation.ContinuousBatchingConfig is generation_config.ContinuousBatchingConfig
        return
    if name in _PACKAGE_GENERATION_CONFIG_NAMES:
        assert getattr(generation, name) is getattr(generation_config, name)
        return
    if name == "PagedAttentionCache":
        assert generation.PagedAttentionCache is paged_attention_cache.PagedAttentionCache
        return
    if name == "GenerationMixin":
        assert generation.GenerationMixin is generation_mixin.GenerationMixin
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
    assert isinstance(object.__new__(generation.PagedAttentionCache), FrameworkPagedAttentionCache)


def test_generation_mixin_is_package_owned_and_framework_compatible():
    from transformers.generation import GenerationMixin as FrameworkGenerationMixin

    assert generation.GenerationMixin is generation_mixin.GenerationMixin
    assert generation.GenerationMixin is not FrameworkGenerationMixin
    assert issubclass(FrameworkGenerationMixin, generation.GenerationMixin)
    assert isinstance(FrameworkGenerationMixin(), generation.GenerationMixin)
    # GenerationMixin is in every model's MRO and must not install a `__class__`
    # descriptor: model instances are reassigned to defuser alias classes.
    assert "__class__" not in generation.GenerationMixin.__dict__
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
    allowed: set[str] = set()
    offenders = [
        line
        for line in result.stdout.splitlines()
        if line not in allowed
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
