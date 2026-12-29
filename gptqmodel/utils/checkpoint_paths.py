# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint selection and containment shared with the standalone PyTorch runtime."""

from gptqmodel_torch.checkpoint_paths import (
    CONFIG_SELECTION_KWARGS,
    INTERNAL_CHECKPOINT_SELECTION_KWARG,
    CheckpointPathError,
    CheckpointSelection,
    assert_auxiliary_copy_allowed,
    assert_source_read_allowed,
    get_config_selection_kwargs,
    normalize_checkpoint_subfolder,
    resolve_checkpoint_path,
    resolve_checkpoint_subfolder,
    validate_relative_checkpoint_path,
)


__all__ = [
    "CONFIG_SELECTION_KWARGS",
    "INTERNAL_CHECKPOINT_SELECTION_KWARG",
    "CheckpointPathError",
    "CheckpointSelection",
    "assert_auxiliary_copy_allowed",
    "assert_source_read_allowed",
    "get_config_selection_kwargs",
    "native_load_options",
    "normalize_checkpoint_subfolder",
    "resolve_checkpoint_path",
    "resolve_checkpoint_subfolder",
    "validate_relative_checkpoint_path",
]


def native_load_options(options):
    """Translate Hub credentials for a native load without modifying the shared selection."""
    return {("auth" if key == "token" else key): value for key, value in options.items()}
