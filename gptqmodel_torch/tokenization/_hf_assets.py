# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Feed native vocabulary readers into package-owned tokenizer providers.

Framework provider classes are left unchanged so their checkpoints keep the
framework behavior. This module never imports Transformers.
"""

import logging
from functools import lru_cache
from pathlib import Path

from tokenizers import AddedToken


def _configure_sentencepiece_backend(extractor, options):
    from gptqmodel_torch.runtime.tokenization_converters import SpmConverter

    vocab = options.pop("vocab", None)
    options.pop("merges", None)
    added = options.get("added_tokens_decoder") or {}
    if isinstance(vocab, dict) and added:
        names = {int(index): str(token) for index, token in added.items()}
        kept = {token for token, index in vocab.items() if index not in names}
        vocab = {(names[i] if i in names and names[i] not in kept else token): i for token, i in vocab.items()}
    user_pieces = {piece.piece for piece in extractor.proto.pieces if piece.type == 4}
    if user_pieces and options.get("additional_special_tokens"):
        options["additional_special_tokens"] = [
            token for token in options["additional_special_tokens"] if str(token) not in user_pieces
        ]
    if extractor.proto.normalizer_spec.add_dummy_prefix and added:
        options["added_tokens_decoder"] = {
            i: AddedToken(**{**token.__getstate__(), "normalized": False}) if isinstance(token, AddedToken) else token
            for i, token in added.items()
        }
    backend = SpmConverter.build_tokenizer_from_spm_proto(
        proto=extractor.proto, vocab=vocab, legacy=options.get("legacy", True),
    )
    if backend is not None:
        options["tokenizer_object"] = backend
        trainer = extractor.proto.trainer_spec
        for role, default in (("bos", "<s>"), ("eos", "</s>"), ("unk", "<unk>")):
            if getattr(trainer, f"{role}_id") >= 0:
                options.setdefault(f"{role}_token", getattr(trainer, f"{role}_piece") or default)
    return options


def _sentencepiece(cls, filename, options):
    from gptqmodel_torch.runtime.tokenization_converters import (
        SLOW_TO_FAST_CONVERTERS,
        SentencePieceExtractor,
    )

    from .engines.sentencepiece_model_pb2 import ModelProto

    extractor = SentencePieceExtractor.__new__(SentencePieceExtractor)
    extractor.proto = ModelProto.FromString(Path(filename).read_bytes())
    options = extractor.extract(cls.model, **options)
    converter = SLOW_TO_FAST_CONVERTERS.get(cls.__name__)
    try:
        if converter is not None and hasattr(converter, "convert_from_spm"):
            options = converter.convert_from_spm(**options)
    except Exception as exc:
        logging.getLogger(__name__).warning("Could not reorder the SentencePiece vocabulary for %s: %s", cls.__name__, exc)
    if hasattr(cls, "convert_from_spm_model"):
        options = cls.convert_from_spm_model(**options)
    if "tokenizer_object" not in options and "__init__" not in cls.__dict__:
        return _configure_sentencepiece_backend(extractor, options)
    return options


def _rank_file(cls, filename, options):
    from gptqmodel_torch.runtime.tokenization_converters import TikTokenConverter

    from .engines.tiktoken import load_tiktoken_bpe

    ranks = load_tiktoken_bpe(filename)

    class _RankConverter(TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(_):
            return ranks

    added = {int(i): token["content"] if isinstance(token, dict) else str(token)
             for i, token in (options.get("added_tokens_decoder") or {}).items()}
    extra = list(options.get("extra_special_tokens") or ())
    last = max(added, default=0)
    if last >= len(ranks):
        positional = [added.get(i, f"<|reserved_token_{i}|>") for i in range(len(ranks), last + 1)]
        present = set(positional)
        extra = positional + [token for token in extra if token not in present]
    options["tokenizer_object"] = _RankConverter(vocab_file=filename, extra_special_tokens=extra).converted()
    return options


@lru_cache(maxsize=128)
def _native_provider(provider):
    from ._framework import TokenizersBackend

    if not issubclass(provider, TokenizersBackend):
        return provider
    # Compatibility checks also match the framework TokenizersBackend (the
    # package class accepts framework instances/classes). Never rewrite the
    # framework class's converters: loading one of its checkpoints must keep
    # the framework behavior.
    module = getattr(provider, "__module__", "") or ""
    if module == "transformers" or module.startswith("transformers."):
        return provider
    # Compatibility checks can match a framework tokenizer that is not a
    # backend; only TokenizersBackend implementations have these converters.
    if not hasattr(provider, "_convert_from_sentencepiece") or not hasattr(provider, "_convert_from_tiktoken"):
        return provider

    def construct(cls, *args, **kwargs):
        return provider(*args, **kwargs)

    overrides = {"__module__": provider.__module__, "__new__": construct}
    # The framework uses the presence of a class-local initializer to decide
    # whether to rebuild a tokenizer backend from its model vocabulary.
    if provider is not TokenizersBackend and "__init__" in provider.__dict__:
        overrides["__init__"] = provider.__init__
    for name, loader in (("_convert_from_sentencepiece", _sentencepiece), ("_convert_from_tiktoken", _rank_file)):
        inherited = getattr(provider, name)
        func = getattr(inherited, "__func__", None)
        # The package and framework backends both define the default converter
        # under the same class name; subclasses that override it keep theirs.
        if func is not None and getattr(func, "__qualname__", "").startswith(f"TokenizersBackend.{name}"):
            overrides[name] = classmethod(loader)
    return type(provider.__name__, (provider,), overrides)


def load_provider(provider, path, *inputs, **kwargs):
    """Load a provider with native vocabulary conversion and preserve its returned type."""
    vocab = kwargs.get("vocab_file", getattr(provider, "vocab_files_names", {}).get("vocab_file"))
    if isinstance(provider, type) and isinstance(vocab, (str, Path)) and str(vocab).endswith(".model"):
        provider = _native_provider(provider)
    return _adopt_owned_provider(provider.from_pretrained(path, *inputs, **kwargs))


_OWNED_PROVIDERS = {}


def register_owned_providers(providers):
    """Register vendored provider -> owned saved-graph subclass mappings."""

    _OWNED_PROVIDERS.update(providers)


def _adopt_owned_provider(tokenizer):
    """Swap a vendored Rust provider for its saved-graph-enabled subclass."""

    owned = _OWNED_PROVIDERS.get(type(tokenizer))
    if owned is None:
        return tokenizer
    # The subclass only adds an ``encode`` override, so replacing the class
    # keeps the initialized Rust backend and every provider attribute.
    object.__setattr__(tokenizer, "__class__", owned)
    return tokenizer


def get_tokenizer_config(model_id_or_path, **kwargs):
    """Return the checkpoint's ``tokenizer_config.json`` (``{}`` when absent)."""

    import json

    from .util import _tokenizer_file

    selection = {
        key: kwargs[key]
        for key in ("revision", "subfolder", "token", "cache_dir", "local_files_only")
        if key in kwargs
    }
    path = _tokenizer_file(model_id_or_path, "tokenizer_config.json", **selection)
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}
