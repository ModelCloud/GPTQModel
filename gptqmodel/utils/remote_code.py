# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility wrapper over the shared leaf dynamic-module helpers."""

from gptqmodel_torch import remote_code as _leaf
from gptqmodel_torch.hub import cached_file, extract_commit_hash, resolve_revision
from gptqmodel_torch.remote_code import (
    _DYNAMIC_MODULE_NAME,
    ClassReference,
    custom_object_save,
    get_relative_import_files,
    get_relative_imports,
    parse_class_reference,
)


def get_class_from_dynamic_module(*args, **kwargs):
    """Load a class from checkpoint Python using this module's hub seams."""

    return _leaf.get_class_from_dynamic_module(
        *args,
        _cached_file=cached_file,
        _resolve_revision=resolve_revision,
        **kwargs,
    )


__all__ = [
    "_DYNAMIC_MODULE_NAME",
    "ClassReference",
    "cached_file",
    "custom_object_save",
    "extract_commit_hash",
    "get_class_from_dynamic_module",
    "get_relative_import_files",
    "get_relative_imports",
    "parse_class_reference",
    "resolve_revision",
]
