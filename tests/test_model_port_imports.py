# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every registered family's package-owned modeling code must import.

A definition can stay in ``MODEL_MAP`` while its modeling module fails at
import time; the family then cannot be constructed, quantized or loaded. Import
the declared config and model classes for every ``LocalModelLoader`` definition
so that an import-line cleanup cannot silently unregister a family.
"""

import pytest

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.local import LocalModelLoader, _local_class


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_registered_model_classes_import(model_type):
    loader = getattr(MODEL_MAP[model_type], "loader", None)
    if not isinstance(loader, LocalModelLoader):
        pytest.skip("definition does not use a package-owned LocalModelLoader")

    for path in (loader.config_class, loader.model_class):
        try:
            _local_class(path)
        except ImportError as exc:
            if "gptqmodel[" in str(exc):
                pytest.skip(f"{model_type} needs an optional dependency: {exc}")
            raise
