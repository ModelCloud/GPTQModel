# Adapted for GPT-QModel from Tokenicer 0.0.30.
# Copyright 2025 ModelCloud.ai
# Copyright 2025 qubitium@modelcloud.ai
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tokenizer engines, local assets, and optional Transformers adapters."""

from importlib import import_module

from .local_asset import load_chat_template, load_qwen_bpe, load_sentencepiece, load_serialized, load_tiktoken


_EXPORT_MODULES = {
    "Encoding": ".engines",
    "EngineConfig": ".engines",
    "SentencePieceBackend": ".engines",
    "SentencePieceProcessor": ".engines",
    "load_tiktoken_bpe": ".engines",
    "register_transformers_equivalent": ".equivalence",
    "render_chat": ".chat",
    "Tokenicer": ".tokenicer",
}


def __getattr__(name):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    *_EXPORT_MODULES, "load_chat_template", "load_qwen_bpe", "load_sentencepiece", "load_serialized", "load_tiktoken",
]
