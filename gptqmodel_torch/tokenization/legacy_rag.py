# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2020 The RAG Authors and The HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RAG tokenizer wrapping a question-encoder and a generator tokenizer."""

import os

from ._framework import AutoTokenizer
from .util import _namespace_config_from_dict, _tokenizer_metadata


_SELECTION_KEYS = (
    "revision",
    "token",
    "cache_dir",
    "local_files_only",
    "force_download",
)


def _config_field(config, name):
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


def _sub_config(value, default_model_type, path):
    if value is None:
        value = {"model_type": default_model_type}
    elif isinstance(value, dict):
        value = dict(value)
        value.setdefault("model_type", default_model_type)
    if isinstance(value, dict):
        return _namespace_config_from_dict(value, path)
    return value


class RagTokenizer:
    def __init__(self, question_encoder, generator):
        self.question_encoder = question_encoder
        self.generator = generator
        self.current_tokenizer = self.question_encoder

    def save_pretrained(self, save_directory):
        if os.path.isfile(save_directory):
            raise ValueError(
                f"Provided path ({save_directory}) should be a directory, not a file"
            )
        os.makedirs(save_directory, exist_ok=True)
        question_encoder_path = os.path.join(
            save_directory, "question_encoder_tokenizer"
        )
        generator_path = os.path.join(save_directory, "generator_tokenizer")
        self.question_encoder.save_pretrained(question_encoder_path)
        self.generator.save_pretrained(generator_path)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        config = kwargs.pop("config", None)
        selection = {
            key: kwargs[key] for key in _SELECTION_KEYS if key in kwargs
        }
        root_subfolder = kwargs.get("subfolder")

        if config is None:
            config_selection = dict(selection)
            if root_subfolder is not None:
                config_selection["subfolder"] = root_subfolder
            payload = _tokenizer_metadata(
                pretrained_model_name_or_path, "config.json", **config_selection
            )
            question_encoder_config = _sub_config(
                payload.get("question_encoder"),
                "dpr",
                pretrained_model_name_or_path,
            )
            generator_config = _sub_config(
                payload.get("generator"), "bart", pretrained_model_name_or_path
            )
        else:
            question_encoder_config = _sub_config(
                _config_field(config, "question_encoder"),
                "dpr",
                pretrained_model_name_or_path,
            )
            generator_config = _sub_config(
                _config_field(config, "generator"),
                "bart",
                pretrained_model_name_or_path,
            )

        prefix = f"{root_subfolder.strip('/')}/" if root_subfolder else ""
        question_encoder = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            config=question_encoder_config,
            subfolder=f"{prefix}question_encoder_tokenizer",
            **selection,
        )
        generator = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            config=generator_config,
            subfolder=f"{prefix}generator_tokenizer",
            **selection,
        )
        return cls(question_encoder=question_encoder, generator=generator)

    def __call__(self, *args, **kwargs):
        return self.current_tokenizer(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.generator.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.generator.decode(*args, **kwargs)

    def _switch_to_input_mode(self):
        self.current_tokenizer = self.question_encoder

    def _switch_to_target_mode(self):
        self.current_tokenizer = self.generator


__all__ = ["RagTokenizer"]
