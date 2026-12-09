# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""X-MOD language routing, floating adapters, and request-local dispatch inputs."""

from collections.abc import Mapping

import torch
from torch import nn

from .bart import _SelfCache, _SourceAdapter
from .encoder_decoder import EncoderDecoderAdapter


def validate_xmod_config(config, width):
    languages = config.setdefault("languages", ("en_XX",))
    if not isinstance(languages, (list, tuple)) or not languages or any(
        not isinstance(name, str) or not name or "." in name for name in languages
    ) or len(set(languages)) != len(languages):
        raise ValueError("X-MOD languages must contain distinct, nonempty adapter names")
    config["languages"] = tuple(languages)
    default = config.get("default_language")
    if default is not None and default not in languages:
        raise ValueError("X-MOD default_language must name a configured adapter")
    reduction = config.setdefault("adapter_reduction_factor", 2)
    if type(reduction) is not int or not 1 <= reduction <= width:
        raise ValueError("X-MOD adapter_reduction_factor must be a positive integer no larger than hidden_size")
    for name, default in (
        ("pre_norm", False), ("adapter_layer_norm", False),
        ("adapter_reuse_layer_norm", True), ("ln_before_adapter", True),
    ):
        if type(config.setdefault(name, default)) is not bool:
            raise ValueError(f"X-MOD {name} must be a boolean")


class XmodCache(_SelfCache):
    language_ids = None


def _language_ids(config, values, count):
    languages = config["languages"]
    if values is None:
        default = config.get("default_language")
        if default is None:
            raise ValueError("X-MOD requires lang_ids or a configured default_language")
        return (languages.index(default),) * count
    if torch.is_tensor(values):
        if values.dtype not in (torch.int32, torch.int64) or values.ndim != 1:
            raise ValueError("X-MOD lang_ids must be an integer vector")
        values = values.tolist()
    if not isinstance(values, (tuple, list)) or len(values) != count or any(
        type(index) is not int or not 0 <= index < len(languages) for index in values
    ):
        raise ValueError("X-MOD lang_ids must select one configured language per batch row")
    return tuple(values)


def language_rows(config, lang_ids, hidden, cache):
    if not hidden.size(0):
        raise ValueError("X-MOD requires at least one batch row")
    previous = cache.language_ids if isinstance(cache, XmodCache) else None
    choices = _language_ids(config, previous if lang_ids is None and previous is not None else lang_ids, hidden.size(0))
    if isinstance(cache, XmodCache):
        if previous is not None and previous != choices:
            raise ValueError("X-MOD continuation must preserve the cached language adapters")
        cache.language_ids = choices
    languages = config["languages"]
    groups = {}
    for row, index in enumerate(choices):
        groups.setdefault(index, []).append(row)
    if len(groups) == 1:
        return ((languages[choices[0]], None),)
    return tuple((languages[index], torch.tensor(rows, device=hidden.device)) for index, rows in groups.items())


class _Bottleneck(nn.Module):
    def __init__(self, width, narrow, activation):
        super().__init__()
        self.dense1 = nn.Linear(width, narrow)
        self.dense2 = nn.Linear(narrow, width)
        self.activate = activation

    def forward(self, hidden):
        return self.dense2(self.activate(self.dense1(hidden)))


class LanguageBank(nn.ModuleDict):
    def __init__(self, languages, width, narrow, activation):
        super().__init__({name: _Bottleneck(width, narrow, activation) for name in languages})

    def forward(self, hidden, routes):
        language, rows = routes[0]
        if rows is None:
            return self[language](hidden)
        result = torch.empty_like(hidden)
        for language, rows in routes:
            result[rows] = self[language](hidden[rows])
        return result


class LanguageAdapter(_SourceAdapter):
    def new_context(self, processor_inputs):
        if not isinstance(processor_inputs, Mapping):
            raise TypeError("X-MOD expects a request input mapping")
        values = dict(processor_inputs)
        mask = values.pop("attention_mask", None)
        unknown = values.keys() - {"lang_ids", "encoder_hidden_states", "encoder_attention_mask"}
        if unknown:
            raise ValueError(f"Unknown X-MOD request fields {sorted(unknown)}")
        values["lang_ids"] = _language_ids(self.decoder.config, values.get("lang_ids"), 1)
        return EncoderDecoderAdapter.new_context(self, {"encoder_outputs": values, "decoder_attention_mask": mask})

    def decode(self, *, encoder_outputs, decoder_input_ids, decoder_attention_mask, cache, **kwargs):
        return self.decoder(input_ids=decoder_input_ids, attention_mask=decoder_attention_mask, cache=cache,
                            **encoder_outputs)
