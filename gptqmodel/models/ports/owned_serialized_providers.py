# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owned saved-graph encode for vendored Rust tokenizer providers.

The vendored classes stay on the Transformers 5.26 ABI and are not edited.
Each owned subclass adds only ``SavedGraphEncodeMixin``, which routes plain
single-string ``encode()`` calls through TokeNicer's native saved graph and
falls back to the provider whenever the graph cannot be verified.
"""

from gptqmodel_torch.tokenization._hf_assets import register_owned_providers
from gptqmodel_torch.tokenization.legacy_gemma import GemmaTokenizer as _GemmaTokenizer
from gptqmodel_torch.tokenization.legacy_roberta import RobertaTokenizer as _RobertaTokenizer
from gptqmodel_torch.tokenization.saved_graph_encode import SavedGraphEncodeMixin

from .native.clip.tokenization_clip import CLIPTokenizer as _CLIPTokenizer
from .native.cohere.tokenization_cohere import CohereTokenizer as _CohereTokenizer
from .native.parakeet.tokenization_parakeet import ParakeetTokenizer as _ParakeetTokenizer
from .native.siglip2.tokenization_siglip2 import Siglip2Tokenizer as _Siglip2Tokenizer


class CLIPTokenizer(SavedGraphEncodeMixin, _CLIPTokenizer):
    __init__ = _CLIPTokenizer.__init__


class CohereTokenizer(SavedGraphEncodeMixin, _CohereTokenizer):
    __init__ = _CohereTokenizer.__init__


class GemmaTokenizer(SavedGraphEncodeMixin, _GemmaTokenizer):
    __init__ = _GemmaTokenizer.__init__


class ParakeetTokenizer(SavedGraphEncodeMixin, _ParakeetTokenizer):
    __init__ = _ParakeetTokenizer.__init__


class RobertaTokenizer(SavedGraphEncodeMixin, _RobertaTokenizer):
    __init__ = _RobertaTokenizer.__init__


class Siglip2Tokenizer(SavedGraphEncodeMixin, _Siglip2Tokenizer):
    __init__ = _Siglip2Tokenizer.__init__


# Vendored provider -> package-owned provider. Callers that already resolved a
# concrete class keep it; only these exact vendored classes are adopted.
OWNED_PROVIDERS = {
    _CLIPTokenizer: CLIPTokenizer,
    _CohereTokenizer: CohereTokenizer,
    _GemmaTokenizer: GemmaTokenizer,
    _ParakeetTokenizer: ParakeetTokenizer,
    _RobertaTokenizer: RobertaTokenizer,
    _Siglip2Tokenizer: Siglip2Tokenizer,
}

register_owned_providers(OWNED_PROVIDERS)

__all__ = [
    "CLIPTokenizer",
    "CohereTokenizer",
    "GemmaTokenizer",
    "OWNED_PROVIDERS",
    "ParakeetTokenizer",
    "RobertaTokenizer",
    "Siglip2Tokenizer",
]
