# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Import tokenicer without leaving its Hugging Face cache redirect behind.

Tokenicer 0.0.29 runs ``_configure_hf_cache()`` when resolving a lazy public
export. That function ``os.environ.setdefault``s ``HF_HOME``,
``HF_HUB_CACHE``, ``TRANSFORMERS_CACHE`` and ``HF_MODULES_CACHE`` to
``/tmp/tokenicer_hf_home`` (#6359). Importing a library must not move where
Hugging Face keeps models, datasets or the ``hf auth login`` token:

* ``datasets`` reads ``HF_HOME`` when it is imported later, so datasets the
  user already prepared under ``~/.cache/huggingface/datasets`` are prepared
  again under ``/tmp`` and ``HF_HUB_OFFLINE=1`` runs cannot find them;
* every child process inherits ``os.environ`` (the vLLM V1 engine core,
  ``lm_eval``, ``vllm serve``, ``accelerate launch``, ``torchrun``,
  multiprocessing ``spawn``), so it resolves hub ids against the empty
  ``/tmp/tokenicer_hf_home/hub`` and looks for the auth token in ``/tmp``.

The shim snapshots the four variables, resolves GPT-QModel's Tokenicer exports,
and restores the snapshot in a ``finally`` block. It restores caller values verbatim,
and a variable the caller left unset is removed again. ``tokenicer`` captures
the cache paths it needs while it is imported, so the restore does not affect
it; only the ``/tmp/tokenicer_hf_home`` directory tree it creates remains.
Importing this module again is a no-op because ``sys.modules`` already holds
``tokenicer``; the snapshot and restore then run against unchanged values.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager


HF_CACHE_ENV_VARS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_MODULES_CACHE",
)


def snapshot_hf_cache_env() -> dict[str, str | None]:
    """Return the caller's current values; ``None`` marks an unset variable."""

    return {name: os.environ.get(name) for name in HF_CACHE_ENV_VARS}


def restore_hf_cache_env(snapshot: Mapping[str, str | None]) -> None:
    """Put ``snapshot`` back: restore caller values and remove unset variables."""

    for name in HF_CACHE_ENV_VARS:
        value = snapshot.get(name)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@contextmanager
def preserved_hf_cache_env() -> Iterator[dict[str, str | None]]:
    """Restore the four HF cache variables even when the wrapped import fails."""

    snapshot = snapshot_hf_cache_env()
    try:
        yield snapshot
    finally:
        restore_hf_cache_env(snapshot)


# Resolve new Tokenicer exports here so lazy access stays inside the restore window.
with preserved_hf_cache_env():
    from tokenicer import (
        Encoding,
        SentencePieceBackend,
        SentencePieceProcessor,
        Tokenicer,
        load_tiktoken_bpe,
        register_transformers_equivalent,
        render_chat,
    )


__all__ = [
    "Encoding",
    "HF_CACHE_ENV_VARS",
    "SentencePieceBackend",
    "SentencePieceProcessor",
    "Tokenicer",
    "load_tiktoken_bpe",
    "preserved_hf_cache_env",
    "register_transformers_equivalent",
    "render_chat",
    "restore_hf_cache_env",
    "snapshot_hf_cache_env",
]
