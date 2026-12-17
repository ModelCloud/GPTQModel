# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned tokenizer conversion integrations.

Adapted from Transformers 5.26:

* ``transformers/integrations/mistral/tokenizer.py`` and ``constants.py``
  (Apache-2.0, Copyright 2026 Mistral AI and The HuggingFace Inc. team).
* ``transformers/integrations/gguf/gguf_tokenizer_mapping.py``
  (Apache-2.0, Copyright 2024 The ggml.ai team, The HuggingFace Inc. team,
  and pygguf author).

The Mistral tekken and GGUF tokenizer conversions use package tokenizer
classes and package runtime helpers. The only remaining framework seam is
the T5 tokenizer used for GGUF unigram vocabularies, which is not ported yet;
it is resolved lazily through the package tokenizer registry when a T5 GGUF
tokenizer is built.
"""

from __future__ import annotations

import base64
import json
import os
from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING

import pcre
from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE

from gptqmodel_torch.gguf_metadata import read_gguf_metadata
from gptqmodel_torch.tokenization.bpe import bytes_to_unicode

from ....utils.hub import CHAT_TEMPLATE_FILE, cached_file
from . import logging
from .import_utils import is_mistral_common_available, requires_backends
from .tokenization_base import generate_merges


if TYPE_CHECKING:
    from .tokenization_tokenizers import TokenizersBackend


if is_mistral_common_available():
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer


logger = logging.get_logger(__name__)


TEKKEN_VOCAB_FILE = "tekken.json"
_LEGACY_CHAT_TEMPLATE_FILE = "chat_template.json"


def is_tekken_vocab_filename(path: str | os.PathLike) -> bool:
    """Return whether *path*'s filename identifies it as a Mistral tekken vocabulary file."""
    basename = os.path.basename(path)
    return "tekken" in basename and basename.endswith(".json")


def _resolve_chat_template(tekken_file: str | os.PathLike, chat_template: str | None) -> str | None:
    """Resolve the chat template to attach during tekken to HF conversion.

    Applies a fixed precedence order:

    1. `chat_template` argument (if not `None`) — returned unchanged.
    2. Sibling `chat_template.jinja` file in the same directory as *tekken_file*.
    3. Sibling `chat_template.json` file — value of its `"chat_template"` key.
    4. Automatic generation via `mistral_common.integrations.chat_templates` (lazy import).
    5. `None` if none of the above succeed.
    """
    # Precedence 1: explicit arg wins (including empty string).
    if chat_template is not None:
        return chat_template

    parent = Path(tekken_file).parent

    # Precedence 2: sibling chat_template.jinja.
    jinja_path = parent / CHAT_TEMPLATE_FILE
    if jinja_path.is_file():
        return jinja_path.read_text(encoding="utf-8")

    # Precedence 3: sibling chat_template.json — KeyError propagates on missing key.
    json_path = parent / _LEGACY_CHAT_TEMPLATE_FILE
    if json_path.is_file():
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        return data["chat_template"]

    # Precedence 4: generate via mistral-common (lazy import inside branch).
    if is_mistral_common_available():
        try:
            from mistral_common.integrations.chat_templates.chat_templates import (
                convert_tokenizer_to_chat_template,
            )

            return convert_tokenizer_to_chat_template(tekken_file)
        except Exception as exc:
            logger.warning_once(
                f"Failed to generate chat template from '{tekken_file}': {exc}. Falling back to no chat template."
            )
            return None

    # Precedence 5: no template available.
    return None


def _probe_file(
    pretrained_model_name_or_path: str | os.PathLike,
    filename: str,
    **cache_kwargs,
) -> str | None:
    """Return the resolved path for *filename* inside *pretrained_model_name_or_path*, or `None`."""
    return cached_file(
        pretrained_model_name_or_path,
        filename,
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=False,
        **cache_kwargs,
    )


def resolve_mistral_format(
    pretrained_model_name_or_path: str | os.PathLike,
    mistral_format: bool | None = None,
    **cache_kwargs,
) -> tuple[bool, str | None]:
    """Resolve whether to use `MistralCommonBackend` for tokenization.

    Probes for `tekken.json` in the checkpoint directory and checks whether
    `mistral-common` is installed to determine the appropriate tokenizer backend.
    """
    if mistral_format is False:
        return (False, None)

    # These are forced below; drop any caller-provided copies (e.g. from AutoProcessor's
    # cached_file_kwargs) to avoid "multiple values for keyword argument" errors.
    cache_kwargs.pop("_raise_exceptions_for_missing_entries", None)
    cache_kwargs.pop("_raise_exceptions_for_connection_errors", None)

    if mistral_format is True:
        if not is_mistral_common_available():
            raise ImportError(
                "mistral_format=True requires `mistral-common`. Install it with: pip install mistral-common"
            )
        # Hub/directory discovery uses strict equality against TEKKEN_VOCAB_FILE (mirroring
        # mistral-common's own discovery rule).
        tekken_file = _probe_file(pretrained_model_name_or_path, TEKKEN_VOCAB_FILE, **cache_kwargs)
        if tekken_file is None:
            raise OSError(
                f"Cannot find '{TEKKEN_VOCAB_FILE}' at '{pretrained_model_name_or_path}'. "
                "Set `mistral_format=False` to use standard HuggingFace files instead."
            )
        return (True, tekken_file)

    # mistral_format is None: auto-detect
    if not is_mistral_common_available():
        return (False, None)

    tekken_file = _probe_file(pretrained_model_name_or_path, TEKKEN_VOCAB_FILE, **cache_kwargs)
    return (tekken_file is not None, tekken_file)


_MAP_SPECIALS = {
    "bos_token": "<s>",
    "eos_token": "</s>",
    "pad_token": "<pad>",
    "unk_token": "<unk>",
}


def _derive_tekken_specials(raw: dict) -> tuple[list[str], int]:
    """Derive the expected special-token strings and special-token count from a parsed tekken.json."""
    config = raw["config"]
    filler_template = "<SPECIAL_{id}>"

    special_tokens_dicts = raw.get("special_tokens")
    if special_tokens_dicts is None:
        # Old tekken format has no special_tokens key; use mistral-common's defaults.
        requires_backends(MistralConverter, ["mistral-common"])
        filler_template = getattr(Tekkenizer, "SPECIAL_TOKEN_TEMPLATE", filler_template)
        special_tokens_dicts = list(Tekkenizer.DEPRECATED_SPECIAL_TOKENS)

    # Only the string order is returned below, not the real ranks: ids are re-derived by
    # enumerating that order, which requires ranks to be contiguous starting at 0.
    declared_ranks = sorted(entry["rank"] for entry in special_tokens_dicts)
    if declared_ranks != list(range(len(declared_ranks))):
        raise ValueError(f"tekken.json special_tokens ranks must be contiguous starting at 0, got {declared_ranks}")

    special_strings = [
        token_str
        for _, token_str in sorted(
            (entry["rank"], str(getattr(entry["token_str"], "value", entry["token_str"])))
            for entry in special_tokens_dicts
        )
    ]

    num_special_tokens = config.get("default_num_special_tokens")
    if num_special_tokens is None:
        num_special_tokens = len(special_strings)

    filler_strings = [filler_template.format(id=i) for i in range(len(special_strings), num_special_tokens)]
    return special_strings + filler_strings, num_special_tokens


class MistralConverter:
    """Converter from Mistral tekken BPE vocab to a HuggingFace `tokenizers.Tokenizer`."""

    def __init__(self, vocab_file: str, add_prefix_space: bool = False, **kwargs):
        """Parse a raw `tekken.json` file into a ready-to-use converter.

        Matches `mistral_common`'s `Tekkenizer.from_file` vocab and special-token layout.
        """
        self._parse_tekken_file(vocab_file, add_prefix_space)

    def _parse_tekken_file(self, vocab_file: str, add_prefix_space: bool) -> None:
        """Parse a tekken.json file and set all instance attributes."""
        with open(vocab_file, encoding="utf-8") as f:
            untyped = json.load(f)

        config = untyped["config"]
        pattern = config["pattern"]
        vocab_size = config.get("default_vocab_size")

        special_token_strings, num_special_tokens = _derive_tekken_specials(untyped)

        additional_special_tokens = [AddedToken(token_str, special=True) for token_str in special_token_strings]

        # Drop padded vocab: keep only the real tokens (matches mistral-common).
        bpe_ranks_raw = untyped["vocab"]
        if vocab_size is not None:
            inner_vocab_size = vocab_size - num_special_tokens
            bpe_ranks_raw = bpe_ranks_raw[:inner_vocab_size]

        bpe_ranks = [base64.b64decode(k["token_bytes"]) for k in bpe_ranks_raw]
        bpe_ranks_dict = {token: rank for rank, token in enumerate(bpe_ranks)}

        vocab, merges = self._extract_merges(bpe_ranks_dict)

        vocab = {k: v + num_special_tokens for k, v in vocab.items()}
        for rank, token_str in enumerate(special_token_strings):
            vocab[token_str] = rank

        self.pattern = pattern
        self.add_prefix_space = add_prefix_space
        self.additional_special_tokens = additional_special_tokens
        self._precomputed_vocab = vocab
        self._precomputed_merges = merges

    @staticmethod
    def _extract_merges(bpe_ranks: dict[bytes, int]) -> tuple[dict[str, int], list[tuple[str, str]]]:
        """Extract a unicode vocab and ordered BPE merge list from byte-level BPE ranks."""
        byte_encoder = bytes_to_unicode()

        @lru_cache
        def token_bytes_to_string(b: bytes) -> str:
            return "".join([byte_encoder[ord(char)] for char in b.decode("latin-1")])

        vocab: dict[str, int] = {}
        all_merges: list[tuple[bytes, bytes, int]] = []

        for token, rank in bpe_ranks.items():
            vocab[token_bytes_to_string(token)] = rank
            if len(token) == 1:
                continue
            local = []
            for index in range(1, len(token)):
                piece_l, piece_r = token[:index], token[index:]
                if piece_l in bpe_ranks and piece_r in bpe_ranks and (piece_l + piece_r) in bpe_ranks:
                    local.append((piece_l, piece_r, rank))
            local = sorted(local, key=lambda x: (bpe_ranks[x[0]], bpe_ranks[x[1]]))
            all_merges.extend(local)

        all_merges = sorted(all_merges, key=lambda val: val[2])
        merges = [(token_bytes_to_string(val[0]), token_bytes_to_string(val[1])) for val in all_merges]
        return vocab, merges

    def tokenizer(self) -> Tokenizer:
        """Build a raw `tokenizers.Tokenizer` with BPE model (no pre/post-processing)."""
        tokenizer = Tokenizer(BPE(self._precomputed_vocab, self._precomputed_merges, fuse_unk=False))
        if hasattr(tokenizer.model, "ignore_merges"):
            tokenizer.model.ignore_merges = True
        return tokenizer

    def converted(self) -> Tokenizer:
        """Build a fully configured `tokenizers.Tokenizer` with pre-tokenizer and decoder."""
        tokenizer = self.tokenizer()
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(self.pattern), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=self.add_prefix_space, use_regex=False),
            ]
        )
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.add_special_tokens(self.additional_special_tokens)

        tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

        return tokenizer


def _resolve_tekken_source(tokenizer: TokenizersBackend) -> str:
    """Locate the on-disk `tekken.json` a tokenizer was built from."""
    vocab_file = tokenizer.init_kwargs.get("vocab_file") or getattr(tokenizer, "vocab_file", None)
    if not (isinstance(vocab_file, str) and is_tekken_vocab_filename(vocab_file) and os.path.isfile(vocab_file)):
        raise OSError(
            "Cannot save in 'mistral' format: the original tekken.json is not available. "
            "Load a native checkpoint (that still contains tekken.json) or install "
            "mistral-common to use MistralCommonBackend."
        )
    return vocab_file


def _check_tekken_vocab_unchanged(tokenizer: TokenizersBackend, vocab_file: str) -> None:
    """Compare *tokenizer*'s vocab against the `tekken.json` it was converted from."""
    with open(vocab_file, encoding="utf-8") as f:
        raw = json.load(f)

    config = raw["config"]
    expected_special_tokens_list, num_special_tokens = _derive_tekken_specials(raw)
    expected_special_tokens = set(expected_special_tokens_list)

    expected_vocab_size = config.get("default_vocab_size")
    if expected_vocab_size is None:
        expected_vocab_size = len(raw["vocab"]) + num_special_tokens

    observed_vocab_size = len(tokenizer)
    observed_added_tokens = {token.content for token in tokenizer.added_tokens_decoder.values()}

    unexpected_tokens = sorted(observed_added_tokens - expected_special_tokens)
    missing_tokens = sorted(expected_special_tokens - observed_added_tokens)
    size_diverges = observed_vocab_size != expected_vocab_size

    if unexpected_tokens or missing_tokens:
        lines = [
            "Cannot save in 'mistral' format: the tokenizer vocab state has diverged from its source "
            "tekken.json, which cannot represent arbitrary added tokens."
        ]
        if unexpected_tokens:
            lines.append(f"Unexpected added tokens: {unexpected_tokens}")
        if missing_tokens:
            lines.append(f"Missing expected special tokens: {missing_tokens}")
        if size_diverges:
            lines.append(f"Vocab size: observed={observed_vocab_size}, expected={expected_vocab_size}")
        lines.append("Use save_format='hf' instead to preserve these changes.")
        raise ValueError("\n".join(lines))

    if size_diverges:
        raise ValueError(
            "Cannot save in 'mistral' format: the tokenizer reports a vocab size of "
            f"{observed_vocab_size}, but its source tekken.json declares {expected_vocab_size} "
            "(via default_vocab_size/default_num_special_tokens). Either the vocab was resized "
            "in this session, in which case use save_format='hf' to preserve the change, or the "
            "source tekken.json is itself inconsistent and should be regenerated with matching "
            "vocab and config sizes."
        )


def save_tekken_format(tokenizer: TokenizersBackend, save_directory: str | os.PathLike) -> tuple[str, ...]:
    """Write a tokenizer back out in native Mistral format by copying its source tekken file."""
    vocab_file = _resolve_tekken_source(tokenizer)
    _check_tekken_vocab_unchanged(tokenizer, vocab_file)

    os.makedirs(save_directory, exist_ok=True)

    # The source may carry a non-canonical name (e.g. tekken_240911.json, accepted by
    # is_tekken_vocab_filename), but the output is always written as TEKKEN_VOCAB_FILE.
    dest = os.path.join(save_directory, TEKKEN_VOCAB_FILE)
    if not (os.path.exists(dest) and os.path.samefile(vocab_file, dest)):
        copyfile(vocab_file, dest)
    return (dest,)


def convert_tekken_tokenizer(
    tokenizer_file: str,
    chat_template: str | None = None,
) -> TokenizersBackend:
    """Build a `TokenizersBackend` from a Mistral `tekken.json` file."""
    from .tokenization import TokenizersBackend

    resolved = _resolve_chat_template(tokenizer_file, chat_template)
    converter = MistralConverter(vocab_file=tokenizer_file, add_prefix_space=False)
    fast = TokenizersBackend(
        tokenizer_object=converter.converted(),
        vocab_file=tokenizer_file,
        chat_template=resolved,
        **_MAP_SPECIALS,
    )
    return fast


GGUF_TOKENIZER_MAPPING = {
    "tokenizer": {
        "ggml.model": "tokenizer_type",
        "ggml.pre": "pre_tokenizer_type",
        "ggml.tokens": "tokens",
        "ggml.scores": "scores",
        "ggml.token_type": "token_type",
        "ggml.merges": "merges",
        "ggml.precompiled_charsmap": "precompiled_charsmap",
        "ggml.bos_token_id": "bos_token_id",
        "ggml.eos_token_id": "eos_token_id",
        "ggml.unknown_token_id": "unk_token_id",
        "ggml.padding_token_id": "pad_token_id",
        "ggml.add_space_prefix": "add_prefix_space",
    },
    "tokenizer_config": {
        "chat_template": "chat_template",
        "ggml.add_bos_token": "add_bos_token",
        "ggml.add_eos_token": "add_eos_token",
    },
}


_SPECIAL_TOKENS = {
    "bos_token": "bos_token_id",
    "eos_token": "eos_token_id",
    "unk_token": "unknown_token_id",
    "pad_token": "padding_token_id",
}

_GGUF_WANTED_FIELDS = frozenset(
    {"general.architecture"}
    | {f"tokenizer.{key}" for renames in GGUF_TOKENIZER_MAPPING.values() for key in renames}
)


def get_gguf_tokenizer(gguf_path: str) -> tuple[str, dict, dict]:
    """`(architecture, tokenizer_dict, tokenizer_config)` for the tokenizer this file describes."""
    metadata, _ = read_gguf_metadata(gguf_path, wanted_fields=_GGUF_WANTED_FIELDS)
    if "general.architecture" not in metadata:
        raise ValueError(f"{gguf_path} has no `general.architecture` in its metadata.")
    architecture = metadata["general.architecture"]
    grouped = {
        group: {name: metadata[f"tokenizer.{key}"] for key, name in renames.items() if f"tokenizer.{key}" in metadata}
        for group, renames in GGUF_TOKENIZER_MAPPING.items()
    }
    tokenizer, tokenizer_config = grouped["tokenizer"], grouped["tokenizer_config"]

    tokenizer_type = tokenizer.get("tokenizer_type")
    if tokenizer_type == "llama":
        # Older files have no flag, and llama.cpp adds BOS to a sentencepiece vocabulary that does not say otherwise.
        tokenizer_config.setdefault("add_bos_token", True)
    elif tokenizer_type == "gemma4":
        # The flag is set, but the reference tokenizer adds no BOS because the chat template writes `<bos>` itself.
        # llama.cpp forces BOS on here (ggml-org/llama.cpp#21500); we follow the reference.
        tokenizer_config["add_bos_token"] = False

    for name, key in _SPECIAL_TOKENS.items():
        token_id = metadata.get(f"tokenizer.ggml.{key}")
        tokenizer_config[name] = tokenizer["tokens"][token_id] if token_id is not None else None
    return architecture, tokenizer, tokenizer_config


def convert_gguf_tokenizer(architecture: str, tokenizer_dict: dict) -> tuple[Tokenizer, dict]:
    tokenizer_type = tokenizer_dict.get("tokenizer_type")
    tokenizer = select_tokenizer_builder(architecture, tokenizer_type)(tokenizer_dict)
    tokenizer = add_gguf_special_tokens(tokenizer, tokenizer_dict)
    tokenizer = set_split_regex(tokenizer, tokenizer_dict)
    return tokenizer.backend_tokenizer, {}


def sentencepiece_tokenizer(tokenizer_dict, tokenizer_class=None, vocab_scores=None):
    """The vocabulary as the file spells it, and merges from the file or recovered from it."""
    if tokenizer_class is None:
        from gptqmodel.models.ports.native.llama.tokenization_llama import LlamaTokenizer

        tokenizer_class = LlamaTokenizer
    vocab = {token: index for index, token in enumerate(tokenizer_dict["tokens"])}
    return tokenizer_class(vocab=vocab, merges=get_merges(tokenizer_dict, vocab_scores))


def phi3_tokenizer(tokenizer_dict):
    """Sentencepiece, but the prefix space comes from a normalizer, not from `Metaspace`."""
    tokenizer = sentencepiece_tokenizer(tokenizer_dict)
    tokenizer.backend_tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Prepend(prepend="\u2581"), normalizers.Replace(pattern=" ", content="\u2581")]
    )
    tokenizer.backend_tokenizer.pre_tokenizer = None
    return tokenizer


def gemma_tokenizer(tokenizer_dict):
    """Sentencepiece, with two fixes Gemma files need."""
    from gptqmodel.models.ports.native.gemma.tokenization_gemma import GemmaTokenizer

    respelled = dict(
        tokenizer_dict,
        tokens=["\u2581" * len(t) if " " in t and not t.strip() else t for t in tokenizer_dict["tokens"]],
    )
    positions = {token: -index for index, token in enumerate(respelled["tokens"])}
    return sentencepiece_tokenizer(respelled, GemmaTokenizer, vocab_scores=positions)


def byte_level_tokenizer(tokenizer_dict):
    """Byte-level BPE."""
    from gptqmodel.models.ports.native.gpt2.tokenization_gpt2 import GPT2Tokenizer

    spelling = bytes_to_unicode()
    alphabet = set(spelling.values())
    vocab = {
        token if set(token) <= alphabet else "".join(spelling[byte] for byte in token.encode("utf-8")): index
        for index, token in enumerate(tokenizer_dict["tokens"])
    }
    return GPT2Tokenizer(vocab=vocab, merges=get_merges(tokenizer_dict))


def _t5_tokenizer_class():
    """Resolve the T5 tokenizer lazily through the package tokenizer registry."""
    from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

    tokenizer_class = tokenizer_class_from_name("T5Tokenizer")
    if tokenizer_class is None:
        raise ImportError("T5Tokenizer is required to build a GGUF unigram tokenizer.")
    return tokenizer_class


_PAD_PLACEHOLDER = pcre.compile(r"^\[PAD\d+\]$")


def unigram_tokenizer(tokenizer_dict):
    """Unigram: a vocabulary of `(token, score)` pairs, and no merges."""
    count = 100
    tokens = list(tokenizer_dict["tokens"])
    blanks = [index for index, token in enumerate(tokens) if _PAD_PLACEHOLDER.match(token)]
    for offset, index in enumerate(blanks[:count]):
        tokens[index] = f"<extra_id_{count - 1 - offset}>"
    tokenizer_class = _t5_tokenizer_class()
    return tokenizer_class(vocab=list(zip(tokens, tokenizer_dict["scores"])))


def get_merges(tokenizer_dict, vocab_scores=None):
    """The merges the file gives, or the ones its vocabulary implies."""
    if "merges" in tokenizer_dict:
        return [tuple(merge.split(" ")) for merge in tokenizer_dict["merges"]]

    tokens = tokenizer_dict["tokens"]
    logger.info("No merges in the file; deriving them from the vocabulary.")
    if vocab_scores is None:
        vocab_scores = dict(zip(tokens, tokenizer_dict["scores"]))
    return generate_merges({token: index for index, token in enumerate(tokens)}, vocab_scores)


def add_gguf_special_tokens(tokenizer, tokenizer_dict):
    """Add the tokens the file marks as control, like `<|endoftext|>`, as special tokens, and the
    ones it marks as user-defined, like `<think>`, as plain added tokens.
    """
    byte_level = tokenizer_dict.get("tokenizer_type") == "gpt2"
    spelled = set(bytes_to_unicode().values()) if byte_level else None
    control = [
        AddedToken(token, normalized=False, special=True)
        for token, token_type in zip(tokenizer_dict["tokens"], tokenizer_dict.get("token_type") or ())
        if token_type == 3 and (spelled is None or set(token) <= spelled)  # 3 is CONTROL
    ]
    if control:
        tokenizer.add_special_tokens({"additional_special_tokens": control}, replace_extra_special_tokens=False)
    # 4 is USER_DEFINED: an added token that is not special, like `<think>`. llama.cpp always matches
    # these whole in the text, so they must be added here too or they get cut into pieces.
    vocab = tokenizer.get_vocab()
    user_defined = [
        AddedToken(token, normalized=False, special=False)
        for token, token_type in zip(tokenizer_dict["tokens"], tokenizer_dict.get("token_type") or ())
        if token_type == 4 and token in vocab
    ]
    if user_defined:
        tokenizer.add_tokens(user_defined)
    return tokenizer


def select_tokenizer_builder(architecture: str, tokenizer_type: str | None):
    """The builder for the tokenizer a file describes, from `tokenizer.ggml.model`."""
    if tokenizer_type == "llama" and architecture in GGUF_SENTENCEPIECE_BUILDERS:
        return GGUF_SENTENCEPIECE_BUILDERS[architecture]
    if tokenizer_type in GGUF_TOKENIZER_TYPES:
        return GGUF_TOKENIZER_TYPES[tokenizer_type]
    raise ValueError(
        f"Cannot build a tokenizer from a GGUF file stating tokenizer {tokenizer_type!r}. "
        f"Supported: {sorted(GGUF_TOKENIZER_TYPES)}."
    )


_LLAMA3_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


_TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


_GPT4O_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


# Mirrors `PRETOKENIZE_REGEX` in the vendored Qwen2/Qwen3.5 tokenizers. The
# values are inlined because importing those modules during runtime
# initialization would be circular.
_QWEN2_SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
_QWEN35_SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

GGUF_PRE_TOKENIZER_SPLITS = {
    "llama3": _LLAMA3_SPLIT,
    "llama-v3": _LLAMA3_SPLIT,
    "llama-bpe": _LLAMA3_SPLIT,
    "falcon3": _LLAMA3_SPLIT,
    "falcon-h1": _LLAMA3_SPLIT,
    "pixtral": _LLAMA3_SPLIT,
    "midm-2.0": _LLAMA3_SPLIT,
    "lfm2": _LLAMA3_SPLIT,
    "jina-v5-nano": _LLAMA3_SPLIT,
    "dbrx": _LLAMA3_SPLIT,
    "smaug-bpe": _LLAMA3_SPLIT,
    "tekken": _TEKKEN_SPLIT,
    "qwen2": _QWEN2_SPLIT,
    "deepseek-r1-qwen": _QWEN2_SPLIT,
    "kormo": _QWEN2_SPLIT,
    "f2llmv2": _QWEN2_SPLIT,
    "megrez": _QWEN2_SPLIT,
    "qwen35": _QWEN35_SPLIT,
    "gpt-4o": _GPT4O_SPLIT,
    "llama4": _GPT4O_SPLIT,
    "kanana2": _GPT4O_SPLIT,
    "talkie": _GPT4O_SPLIT,
    "minimax-m2": _GPT4O_SPLIT,
}


def set_split_regex(tokenizer, tokenizer_dict):
    """Split text the way this vocabulary's merges were learned."""
    split = GGUF_PRE_TOKENIZER_SPLITS.get(tokenizer_dict.get("pre_tokenizer_type"))
    if split is not None:
        tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(split), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
    return tokenizer


def _gemma4_tokenizer(tokenizer_dict):
    from gptqmodel.models.ports.native.gemma.tokenization_gemma import GemmaTokenizer

    return sentencepiece_tokenizer(tokenizer_dict, tokenizer_class=GemmaTokenizer)


GGUF_SENTENCEPIECE_BUILDERS = {
    "gemma": gemma_tokenizer,
    "gemma2": gemma_tokenizer,
    "gemma3": gemma_tokenizer,
    "phi3": phi3_tokenizer,
}

GGUF_TOKENIZER_TYPES = {
    "gpt2": byte_level_tokenizer,
    "llama": sentencepiece_tokenizer,
    "t5": unigram_tokenizer,
    "gemma4": _gemma4_tokenizer,
}


__all__ = [
    "GGUF_PRE_TOKENIZER_SPLITS",
    "GGUF_SENTENCEPIECE_BUILDERS",
    "GGUF_TOKENIZER_MAPPING",
    "GGUF_TOKENIZER_TYPES",
    "MistralConverter",
    "TEKKEN_VOCAB_FILE",
    "add_gguf_special_tokens",
    "byte_level_tokenizer",
    "convert_gguf_tokenizer",
    "convert_tekken_tokenizer",
    "gemma_tokenizer",
    "get_gguf_tokenizer",
    "get_merges",
    "is_tekken_vocab_filename",
    "phi3_tokenizer",
    "resolve_mistral_format",
    "save_tekken_format",
    "select_tokenizer_builder",
    "sentencepiece_tokenizer",
    "set_split_regex",
    "unigram_tokenizer",
]
