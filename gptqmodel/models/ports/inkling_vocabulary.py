# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve physical Inkling LM head rows from local checkpoint tensor headers."""

import json
from pathlib import Path


def inkling_shards(path, subfolder):
    from ...weight_loader import safe_open

    root = Path(path) / (subfolder or "")
    index = root / "model.safetensors.index.json"
    archive = root / "model.safetensors"
    if index.is_file():
        return root, json.loads(index.read_text())["weight_map"]
    if archive.is_file():
        with safe_open(archive) as tensors:
            return root, dict.fromkeys(tensors.keys(), archive.name)
    return root, {}


def read_output_rows(config, root, shards):
    from ...weight_loader import safe_open

    for name in ("lm_head.weight", "model.llm.unembed.weight"):
        if name in shards and (root / shards[name]).is_file():
            with safe_open(root / shards[name]) as tensors:
                rows = tensors.get_slice(name).get_shape()[0]
            vars(config)["vocabulary"] = config.vocabulary.with_output_rows(rows)
            return


class InklingCheckpointVocabulary:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        loaded = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        config = loaded[0] if isinstance(loaded, tuple) else loaded
        read_output_rows(config.get_text_config(), *inkling_shards(pretrained_model_name_or_path, kwargs.get("subfolder")))
        return loaded
