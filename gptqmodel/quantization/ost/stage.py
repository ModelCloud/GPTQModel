# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Post-fusion checkpoint staging for OSTQuant.

The transformation stage needs every source weight resident while it trains
and fuses. The GPTQ loop that follows does not: it walks one decoder layer at a
time and already knows how to materialize a meta shell from a
``CheckpointSource``. Writing the fused model to a temporary safetensors
checkpoint and reopening it as that shell lets the loop stage layers on demand
instead of keeping the whole fused model resident.
"""

from __future__ import annotations

import copy
import tempfile
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from ...utils.logger import setup_logger


log = setup_logger()


@dataclass
class StagedFusedCheckpoint:
    """One temporary checkpoint and the source that reads it back."""

    directory: Any
    source: Any

    @property
    def path(self) -> str:
        return self.directory.name


def _model_init_kwargs(model: nn.Module) -> dict:
    """Reuse the load-time model kwargs so the shell matches the fused model."""

    stored = getattr(model, "_model_init_kwargs", None)
    kwargs = dict(stored) if isinstance(stored, Mapping) else {}
    kwargs.pop("_fast_init", None)
    kwargs.pop("trust_remote_code", None)
    kwargs.pop("code_revision", None)
    if "dtype" not in kwargs:
        dtype = getattr(model, "dtype", None)
        if isinstance(dtype, torch.dtype):
            kwargs["dtype"] = dtype
    return kwargs


def stage_fused_model(owner, model: nn.Module, *, logger=None) -> bool:
    """Write ``model`` to a temporary checkpoint and replace it with a meta shell.

    Returns ``True`` when the owner now reads the fused weights through a
    ``CheckpointSource``. Staging is an optional memory trade: a failed save,
    shell build or checkpoint open leaves the caller's fused model untouched
    and returns ``False``.
    """

    from ...utils.hf import build_shell_model, load_model_config
    from ...weight_loader.source import CheckpointSource

    logger = logger or log
    definition = type(owner)
    trust_remote_code = bool(getattr(owner, "trust_remote_code", False))
    init_kwargs = _model_init_kwargs(model)
    directory = tempfile.TemporaryDirectory(
        prefix="gptqmodel-ost-fused-", ignore_cleanup_errors=True
    )
    try:
        model.save_pretrained(
            directory.name,
            safe_serialization=True,
        )
        config = load_model_config(
            directory.name,
            trust_remote_code=trust_remote_code,
        )
        shell = build_shell_model(
            definition.loader,
            config=config,
            trust_remote_code=trust_remote_code,
            **init_kwargs,
        )
        source = CheckpointSource.from_checkpoint(
            model_local_path=directory.name,
            config=config,
            model_init_kwargs=init_kwargs,
            module_tree=copy.deepcopy(getattr(definition, "module_tree", None)),
            hf_conversion_map_reversed=copy.deepcopy(
                definition.resolve_hf_conversion_map_reversed(target_model=shell)
            ),
            target_model=shell,
            checkpoint_aliases=getattr(definition, "lazy_checkpoint_aliases", ()),
            zero_pad_row_suffixes=getattr(
                definition, "lazy_zero_pad_row_suffixes", ()
            ),
        )
        if source is None:
            raise RuntimeError("the temporary checkpoint could not be opened")

        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            shell.generation_config = copy.deepcopy(generation_config)
        shell.eval()
        shell._model_init_kwargs = init_kwargs
    except Exception as exc:
        try:
            directory.cleanup()
        except OSError as cleanup_exc:
            # Best-effort cleanup: the temporary directory is also removed by
            # its finalizer, so a failed removal must not mask the real error.
            logger.debug(
                "OSTQuant: could not remove the staging directory after a "
                "failed staging attempt (%s).",
                type(cleanup_exc).__name__,
            )
        logger.warn(
            "OSTQuant: could not stage the fused checkpoint (%s: %s); keeping the "
            "materialized model.",
            type(exc).__name__,
            exc,
        )
        return False

    # Every fallible step is done: swapping the shell in cannot leave a
    # partially replaced owner behind.
    owner.model = shell
    owner.checkpoint_source = source
    owner._ost_staged_checkpoint = StagedFusedCheckpoint(
        directory=directory,
        source=source,
    )
    logger.info(
        "OSTQuant: staged the fused weights to a temporary checkpoint; the "
        "GPTQ loop will materialize modules on demand."
    )
    return True


def release_staged_checkpoint(owner) -> bool:
    """Drop the temporary checkpoint once every module is materialized.

    A failed run may leave decoder layers on meta for the loop's recovery to
    fill. Keep the checkpoint in that case so those layers remain readable;
    the owning temporary directory is still released when the owner is
    collected.
    """

    staged = getattr(owner, "_ost_staged_checkpoint", None)
    if not isinstance(staged, StagedFusedCheckpoint):
        return False
    model = getattr(owner, "model", None)
    if isinstance(model, nn.Module) and (
        any(tensor.is_meta for tensor in model.parameters())
        or any(tensor.is_meta for tensor in model.buffers())
    ):
        log.warn(
            "OSTQuant: keeping the staged fused checkpoint because the model "
            "still has meta tensors."
        )
        return False

    owner._ost_staged_checkpoint = None
    if getattr(owner, "checkpoint_source", None) is staged.source:
        owner.checkpoint_source = None
    try:
        staged.directory.cleanup()
    except OSError as exc:
        log.warn(
            "OSTQuant: could not remove the staged fused checkpoint (%s).",
            type(exc).__name__,
        )
        return False
    return True


def staged_checkpoint_path(owner) -> Optional[str]:
    """Return the active staged checkpoint path for diagnostics and tests."""

    staged = getattr(owner, "_ost_staged_checkpoint", None)
    return staged.path if isinstance(staged, StagedFusedCheckpoint) else None


__all__ = [
    "StagedFusedCheckpoint",
    "release_staged_checkpoint",
    "stage_fused_model",
    "staged_checkpoint_path",
]
