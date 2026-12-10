# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inkling text embedding rows, LM-head rows and visible logits."""

from dataclasses import dataclass, field
from typing import ClassVar

from .config_group import FlatConfigGroup


@dataclass(frozen=True, init=False)
class VocabularyConfig(FlatConfigGroup):
    embedding_rows: int
    visible_tokens: int
    output_rows: int
    _implicit_visible: bool = field(repr=False, compare=False)
    _implicit_output: bool = field(repr=False, compare=False)
    default_visible: ClassVar[int | None] = None

    wire_fields = {
        "vocab_size": "embedding_rows",
        "unpadded_vocab_size": "visible_tokens",
        "lm_head_size": "output_rows",
    }

    def __init__(self, embedding_rows=201024, visible_tokens=None, output_rows=None):
        object.__setattr__(self, "_implicit_visible", visible_tokens is None)
        object.__setattr__(self, "_implicit_output", output_rows is None)
        if type(embedding_rows) is not int or embedding_rows < 1:
            raise ValueError("Inkling embedding_rows must be a positive integer")
        if visible_tokens is None:
            visible_tokens = embedding_rows if self.default_visible is None else min(self.default_visible, embedding_rows)
        if output_rows is None:
            output_rows = visible_tokens
        if (type(output_rows) is not int or type(visible_tokens) is not int
                or not 0 < visible_tokens <= output_rows):
            raise ValueError("Inkling requires 0 < visible_tokens <= output_rows")
        object.__setattr__(self, "embedding_rows", embedding_rows)
        object.__setattr__(self, "visible_tokens", visible_tokens)
        object.__setattr__(self, "output_rows", output_rows)

    @classmethod
    def from_config(cls, config, group_name):
        vocabulary = super().from_config(config, group_name)
        if cls.default_visible is None and config.get("tie_word_embeddings"):
            return vocabulary.with_default_output_rows(vocabulary.embedding_rows)
        return vocabulary

    def with_default_output_rows(self, rows):
        if self._implicit_output and self.output_rows != rows:
            return self.with_output_rows(rows)
        return self

    @classmethod
    def translate(cls, config, group_name, *, checkpoint, source=None):
        grouped = group_name in config
        super().translate(config, group_name, checkpoint=checkpoint, source=source)
        if not checkpoint:
            vocabulary = config[group_name]
            if vocabulary.output_rows > vocabulary.embedding_rows:
                raise ValueError("Standalone Inkling output rows exceed embedding rows")
        elif grouped and source is None and config.get("lm_head_size") is None:
            config.pop("lm_head_size", None)

    def constructor_options(self):
        options = self.to_checkpoint()
        if self._implicit_output:
            del options["lm_head_size"]
        return options

    def checkpoint_value(self, wire):
        if wire == "unpadded_vocab_size" and self._implicit_visible and self.default_visible is None:
            return None
        if wire == "lm_head_size" and self._implicit_output:
            return None
        return super().checkpoint_value(wire)

    def with_output_rows(self, rows):
        """Use checkpoint tensor rows while preserving whether the config declared a head size."""
        updated = self.with_checkpoint_field("lm_head_size", rows)
        object.__setattr__(updated, "_implicit_output", self._implicit_output)
        return updated

    def with_checkpoint_field(self, wire, value):
        return type(self).from_config(self.to_checkpoint() | {wire: value}, "vocabulary")


class Inkling2VocabularyConfig(VocabularyConfig):
    default_visible = 200058


INKLING_TEXT_TYPES = {
    "inkling_mm_model": "inkling_text",
    "inkling2": "inkling2_text",
    "inkling2_loop": "inkling2_loop_text",
}
INKLING_VOCABULARIES = {
    "inkling_text": VocabularyConfig,
    "inkling2_text": Inkling2VocabularyConfig,
    "inkling2_loop_text": Inkling2VocabularyConfig,
}


def with_output_rows(config, rows):
    """Apply an explicit output tensor layout to a normalized standalone text or composite config."""
    if rows is None:
        return config
    config = config.copy()
    if "text_config" in config:
        config["text_config"] = with_output_rows(config["text_config"], rows)
    else:
        config["vocabulary"] = config["vocabulary"].with_output_rows(rows)
    return config
