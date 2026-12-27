# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Audit that mapped tokenizer classes resolve to package-owned implementations."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

from gptqmodel_torch.tokenization._tokenizer_classes import (
    TOKENIZER_MAPPING_NAMES,
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)


REPO = Path(__file__).resolve().parents[1]

# Every mapped tokenizer class must be package-owned.
UNPORTED_MAPPED_TOKENIZERS = frozenset()


def _mapped_tokenizer_names() -> list[str]:
    return sorted({name for name in TOKENIZER_MAPPING_NAMES.values() if name})


def test_all_mapped_tokenizers_are_package_owned():
    mapped = set(_mapped_tokenizer_names())
    assert UNPORTED_MAPPED_TOKENIZERS <= mapped
    unresolved = {
        name for name in _mapped_tokenizer_names() if package_tokenizer_class_from_name(name) is None
    }
    assert unresolved == UNPORTED_MAPPED_TOKENIZERS


def test_resolved_mapped_tokenizers_are_package_owned_and_unported_resolve_to_none():
    resolved = 0
    for name in _mapped_tokenizer_names():
        package_class = package_tokenizer_class_from_name(name)
        lookup = tokenizer_class_from_name(name)
        if package_class is None:
            assert lookup is None, name
            continue
        resolved += 1
        assert package_class.__module__.startswith(("gptqmodel.", "gptqmodel_torch.", "tokenicer.compat.")), (
            name,
            package_class.__module__,
        )
        assert lookup is package_class, name
    assert resolved


def test_mapped_package_tokenizers_resolve_without_transformers():
    resolved = [
        name for name in _mapped_tokenizer_names() if package_tokenizer_class_from_name(name) is not None
    ]
    script = """
        import importlib.abc
        import json
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import gptqmodel  # noqa: F401 - registers the package tokenizer resolver

        from gptqmodel_torch.tokenization._tokenizer_classes import package_tokenizer_class_from_name

        for name in json.loads(sys.argv[1]):
            tokenizer_class = package_tokenizer_class_from_name(name)
            assert tokenizer_class is not None, name
            assert tokenizer_class.__module__.startswith(("gptqmodel.", "gptqmodel_torch.", "tokenicer.compat.")), (
                name,
                tokenizer_class.__module__,
            )
        assert package_tokenizer_class_from_name("UnportedTokenizer") is None
        assert "transformers" not in sys.modules
        print("TOKENIZER_REGISTRY_WITHOUT_TRANSFORMERS_OK")
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), json.dumps(resolved)],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "TOKENIZER_REGISTRY_WITHOUT_TRANSFORMERS_OK" in result.stdout
