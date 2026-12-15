# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility for the published DeepSeek ByteLevel tokenizer profile."""

import json
from pathlib import Path

from transformers.tokenization_utils_tokenizers import TokenizersBackend as _RustTokenizersBackend
from transformers.utils.hub import cached_file

from .owned_bytelevel import _EXPLICIT_PIPELINE, OwnedByteLevelDecode, _native_decoder_builder
from .saved_graph_encode import SavedGraphEncodeMixin, saved_graph_supported


_DOWNLOAD_KEYS = {"cache_dir", "force_download", "local_files_only", "token", "revision", "subfolder", "_commit_hash"}
_RELEASE_POST_PROCESSOR = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True}


class TokenizersBackend(SavedGraphEncodeMixin, OwnedByteLevelDecode, _RustTokenizersBackend):
    pass


def _checkpoint_json(path, filename, options):
    resolved = cached_file(
        path, filename, _raise_exceptions_for_missing_entries=False,
        **{key: value for key, value in options.items() if key in _DOWNLOAD_KEYS},
    )
    return {} if resolved is None else json.loads(Path(resolved).read_bytes())


def load_release_bytelevel(path, options, *, metadata=None, graph=None):
    """Use the release's Llama-fast BOS/EOS configuration for its ByteLevel BPE."""
    if _EXPLICIT_PIPELINE.intersection(options):
        return None
    if metadata is None:
        metadata = _checkpoint_json(path, "tokenizer_config.json", options)
    if (
        not isinstance(metadata, dict)
        or metadata.get("tokenizer_class") != "LlamaTokenizerFast"
        or type(metadata.get("add_bos_token")) is not bool
    ):
        return None
    if graph is None:
        graph = _checkpoint_json(path, "tokenizer.json", options)
    if not isinstance(graph, dict):
        return None
    model = graph.get("model")
    decoder = graph.get("decoder")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or not isinstance(decoder, dict)
        or decoder.get("type") != "ByteLevel"
        or graph.get("post_processor") != _RELEASE_POST_PROCESSOR
    ):
        return None

    kwargs = dict(options)
    for role in ("add_bos_token", "add_eos_token"):
        if type(metadata.get(role)) is bool:
            kwargs.setdefault(role, metadata[role])
    builder = _native_decoder_builder()
    # The saved-graph encoder does not depend on the native decoder, so the
    # owned class still wins on interpreters without one.
    provider = (
        TokenizersBackend
        if builder is not None or saved_graph_supported()
        else _RustTokenizersBackend
    )
    tokenizer = provider.from_pretrained(path, **kwargs)
    if builder is not None:
        tokenizer._enable_owned_decode(builder)
    return tokenizer
