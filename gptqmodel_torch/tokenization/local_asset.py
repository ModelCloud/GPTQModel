# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Adapt standalone checkpoint arguments to the published Tokenicer loaders."""

from tokenicer.compat.tokenization import local_asset
from tokenicer.compat.tokenization.local_asset import (
    _NativeSerializedTokenizer as _NativeSerializedTokenizer,
)
from tokenicer.compat.tokenization.local_asset import _QWEN_PRETOKENIZE as _QWEN_PRETOKENIZE
from tokenicer.compat.tokenization.local_asset import load_chat_template as load_chat_template


def load_serialized(src):
    return local_asset.load_serialized(src)


def load_qwen_bpe(src, *, merges, config):
    return local_asset.load_qwen_bpe(src, merges_file=merges, tokenizer_config_file=config)


def load_sentencepiece(src, *, add_bos=False, add_eos=False, engine_config=None):
    return local_asset.load_sentencepiece(src, add_bos=add_bos, add_eos=add_eos, engine_config=engine_config)


def load_tiktoken(src, *, pattern, special_tokens, expected_hash=None, engine_config=None):
    return local_asset.load_tiktoken(
        src, pattern=pattern, special_tokens=special_tokens, expected_hash=expected_hash, engine_config=engine_config,
    )
