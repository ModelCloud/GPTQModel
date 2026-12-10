# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Local Qwen tokenizer assets shared by standalone media processors."""

from . import load_tokenizer
from .checkpoint_metadata import source_file


def _load_qwen_marker_tokenizer(directory, marker, token_id):
    asset = source_file(directory, "tokenizer.json")
    if asset.is_file():
        tokenizer = load_tokenizer(asset)
        if tokenizer.encode(marker, add_special_tokens=False) == [token_id]:
            return tokenizer
    # Original Qwen2 media releases declare their markers in a separate tokenizer config.
    tokenizer = load_tokenizer(
        source_file(directory, "vocab.json"), asset_format="qwen_bpe",
        merges_file=source_file(directory, "merges.txt"),
        tokenizer_config_file=source_file(directory, "tokenizer_config.json"),
    )
    if tokenizer.encode(marker, add_special_tokens=False) != [token_id]:
        raise ValueError(f"Qwen tokenizer and checkpoint disagree on {marker}")
    return tokenizer
