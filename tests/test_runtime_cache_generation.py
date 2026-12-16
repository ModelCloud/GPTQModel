# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The cache seam re-exports framework objects; generation owns its pure helpers.

``GenerationMixin._prepare_cache_for_generation`` builds a cache and hands it to
``forward``, and the ports reject foreign caches with ``isinstance``. Until
generation itself is package-owned, the decode loop, config and cache objects
must be the *same* objects the framework exposes. Logits processors, stopping
criteria and streamers are package-owned in ``runtime.generation_primitives``.
"""

import importlib

import pytest
import transformers
import transformers.cache_utils
import transformers.generation

from gptqmodel.models.ports.runtime import cache, generation, generation_primitives


CACHE_SOURCE = transformers.cache_utils
GENERATION_SOURCES = {
    "transformers.generation": transformers.generation,
    "transformers.generation.configuration_utils": importlib.import_module(
        "transformers.generation.configuration_utils"
    ),
    "transformers.generation.continuous_batching.cache": importlib.import_module(
        "transformers.generation.continuous_batching.cache"
    ),
    "transformers.generation.logits_process": importlib.import_module("transformers.generation.logits_process"),
    "transformers.generation.utils": importlib.import_module("transformers.generation.utils"),
}


@pytest.mark.parametrize("name", cache.__all__)
def test_cache_exports_are_the_framework_objects(name):
    assert getattr(cache, name) is getattr(CACHE_SOURCE, name)


@pytest.mark.parametrize("name", generation.__all__)
def test_generation_exports_are_the_framework_objects(name):
    if name in generation_primitives.__all__:
        assert getattr(generation, name) is getattr(generation_primitives, name)
        return
    expected = None
    for module in GENERATION_SOURCES.values():
        if hasattr(module, name):
            expected = getattr(module, name)
            break
    assert expected is not None, name
    assert getattr(generation, name) is expected


def test_generation_mixin_is_the_one_generation_builds_caches_with():
    assert generation.GenerationMixin is transformers.generation.GenerationMixin
    # The mixin's cache factory must produce an instance our seam's Cache accepts.
    assert issubclass(cache.DynamicCache, cache.Cache)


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
