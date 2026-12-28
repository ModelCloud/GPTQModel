# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenicer.compat.models.qwen3_5_tokenizer import (
    Qwen3_5Tokenizer as Qwen3_5Tokenizer,
)
from tokenicer.compat.models.qwen3_5_tokenizer import (
    select_owned_provider,
)
from tokenicer.compat.tokenization.tokenicer import Tokenicer

from .native.auto import NativeTokenizer


class Qwen3_5TokenizerLoader:
    @classmethod
    def load(cls, src, *, model_type=None, config=None, **kwargs):
        kwargs.pop("trust_remote_code", None)
        provider = NativeTokenizer.tokenizer_class(
            src, model_type=model_type, config=config, **kwargs
        )
        provider, builder = select_owned_provider(provider, kwargs)
        tokenizer = Tokenicer.load_provider(provider, src, **kwargs)
        if builder is not None and type(tokenizer) is provider:
            tokenizer._enable_owned_decode(builder)
        return tokenizer
