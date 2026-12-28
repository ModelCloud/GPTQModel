# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Connect Tokenicer to GPT-QModel's authorized checkpoint asset loaders."""

import os

from tokenicer.compat.host import bind_asset_services

from .. import hub
from ..checkpoint_paths import (
    assert_source_read_allowed,
    resolve_checkpoint_path,
    resolve_checkpoint_subfolder,
)
from ..version import __version__


def _read_gguf_metadata(*args, **kwargs):
    from ..gguf_metadata import read_gguf_metadata

    return read_gguf_metadata(*args, **kwargs)


def _tokenizer_file(path, filename, **kwargs):
    if not isinstance(path, (str, os.PathLike)):
        return None
    path = os.fspath(path)
    if os.path.isdir(path):
        root = resolve_checkpoint_subfolder(path, kwargs.get("subfolder"))
        resolved = resolve_checkpoint_path(
            root,
            filename,
            kind="tokenizer file",
            follow_symlinks=False,
        )
        if not os.path.isfile(resolved):
            return None
        assert_source_read_allowed(root, resolved, kind="tokenizer file")
        return resolved
    if os.path.exists(path):
        return None

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HFValidationError

    selection = {
        key: kwargs[key]
        for key in (
            "revision",
            "subfolder",
            "cache_dir",
            "token",
            "local_files_only",
            "force_download",
            "repo_type",
        )
        if key in kwargs
    }
    if selection.get("subfolder") is not None:
        selection["subfolder"] = resolve_checkpoint_subfolder("", selection["subfolder"])
    try:
        return hf_hub_download(path, filename, **selection)
    except (OSError, HFValidationError):
        return None


def _read_model_config_metadata(*args, **kwargs):
    from ..checkpoint_metadata import read_model_config_metadata

    return read_model_config_metadata(*args, **kwargs)


def _get_class_from_dynamic_module(*args, **kwargs):
    from ..remote_code import get_class_from_dynamic_module

    return get_class_from_dynamic_module(*args, **kwargs)


bind_asset_services(
    cached_file=hub.cached_file,
    snapshot_download=hub.snapshot_download,
    tokenizer_file=_tokenizer_file,
    compatibility_library="gptqmodel",
    resolve_revision=hub.resolve_revision,
    has_file=hub.has_file,
    list_repo_templates=hub.list_repo_templates,
    compatibility_version=lambda: __version__,
    read_gguf_metadata=_read_gguf_metadata,
    read_model_config_metadata=_read_model_config_metadata,
    get_class_from_dynamic_module=_get_class_from_dynamic_module,
)
