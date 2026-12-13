# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Load explicitly selected local tokenizer assets."""

import json
from array import array
from inspect import signature
from pathlib import Path


__all__ = ["load_chat_template", "load_qwen_bpe", "load_sentencepiece", "load_serialized", "load_tiktoken"]


def load_chat_template(*args, **kwargs):
    """Render a local chat template, importing the Tokenicer engine on demand."""
    from .chat_asset import load_chat_template as _load_chat_template

    return _load_chat_template(*args, **kwargs)

_QWEN_PRETOKENIZE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SPECIAL_TOKEN_FIELDS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")


def normalize_legacy_metaspace(metadata):
    """Translate only legacy boolean-only Metaspace nodes in tokenizer pipelines."""
    def visit(node):
        if not isinstance(node, dict):
            return False
        changed = False
        if node.get("type") == "Metaspace" and "prepend_scheme" not in node and "add_prefix_space" in node:
            prefix = node["add_prefix_space"]
            if not isinstance(prefix, bool):
                raise ValueError("Tokenicer: legacy Metaspace add_prefix_space must be a boolean")
            node["prepend_scheme"] = "always" if prefix else "never"
            del node["add_prefix_space"]
            changed = True
        elif node.get("type") == "Sequence":
            for field in ("pretokenizers", "decoders"):
                for child in node.get(field, []):
                    changed = visit(child) or changed
        return changed

    pre = visit(metadata.get("pre_tokenizer"))
    decoder = visit(metadata.get("decoder"))
    return pre or decoder


class _SerializedTokenizer:
    def __init__(self, backend):
        self._backend = backend

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)


class _NativeSerializedTokenizer:
    """Preserve the explicit GPT-QModel asset API for TokeNicer graphs."""

    def __init__(self, backend):
        self._backend = backend

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._backend.encode(text, special_tokens=add_special_tokens)

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)


def _has_simple_added_tokens(entries):
    return all(
        isinstance(entry, dict)
        and isinstance(entry.get("content"), str)
        and entry["content"].isascii()
        and not any(entry.get(key) for key in ("normalized", "lstrip", "rstrip", "single_word"))
        for entry in entries
    )


def _has_qualified_qwen_graph(graph):
    """Restrict native routing to the published Qwen2, Qwen3 and Qwen4 graph stages."""
    pre = graph.get("pre_tokenizer") or {}
    decoder = graph.get("decoder") or {}
    processor = graph.get("post_processor") or {}
    entries = graph.get("added_tokens", ())
    if not all(isinstance(node, dict) for node in (pre, decoder, processor)):
        return False
    stages = pre.get("pretokenizers", ())
    if (
        graph.get("version") != "1.0"
        or pre.get("type") != "Sequence"
        or not isinstance(stages, list)
        or len(stages) != 2
        or not all(isinstance(stage, dict) for stage in stages)
        or not isinstance(entries, (list, tuple))
        or decoder.get("type") != "ByteLevel"
        or processor.get("type") not in (None, "ByteLevel")
        or graph.get("normalizer") not in (None, {"type": "NFC"})
        or graph.get("padding") is not None
        or graph.get("truncation") is not None
    ):
        return False
    split, bytelevel = stages
    pattern = split.get("pattern") or {}
    qwen4_pattern = _QWEN_PRETOKENIZE.replace(
        r"\p{L}+", r"[\p{L}\p{M}]+"
    ).replace(r"[^\s\p{L}\p{N}]", r"[^\s\p{L}\p{M}\p{N}]")
    return (
        split.get("type") == "Split"
        and isinstance(pattern, dict)
        and pattern.get("Regex") in (_QWEN_PRETOKENIZE, qwen4_pattern)
        and split.get("behavior") == "Isolated"
        and split.get("invert") is False
        and bytelevel.get("type") == "ByteLevel"
        and bytelevel.get("add_prefix_space") is False
        and bytelevel.get("use_regex") is False
        and _has_simple_added_tokens(entries)
    )


def _has_qualified_classic_bytelevel_graph(graph):
    """Recognize the explicit BART/RoBERTa and SmolLM2 graph profiles."""
    pre = graph.get("pre_tokenizer") or {}
    decoder = graph.get("decoder") or {}
    processor = graph.get("post_processor") or {}
    entries = graph.get("added_tokens", ())
    if (
        graph.get("version") != "1.0"
        or not all(isinstance(node, dict) for node in (pre, decoder, processor))
        or not isinstance(entries, (list, tuple))
        or decoder.get("type") != "ByteLevel"
        or any(graph.get(field) is not None for field in ("normalizer", "padding", "truncation"))
    ):
        return False

    roberta = pre.get("type") == "ByteLevel" and processor.get("type") == "RobertaProcessing"
    if roberta:
        bytelevel = pre
        if not all(
            isinstance(processor.get(role), list)
            and len(processor[role]) == 2
            and isinstance(processor[role][0], str)
            and type(processor[role][1]) is int
            for role in ("cls", "sep")
        ):
            return False
    else:
        stages = pre.get("pretokenizers", ())
        if (
            pre.get("type") != "Sequence"
            or processor.get("type") is not None
            or not isinstance(stages, list)
            or len(stages) != 2
            or stages[0] != {"type": "Digits", "individual_digits": True}
            or not isinstance(stages[1], dict)
        ):
            return False
        bytelevel = stages[1]

    return (
        bytelevel.get("type") == "ByteLevel"
        and bytelevel.get("add_prefix_space") is False
        and bytelevel.get("use_regex", True) is True
        and all(
            isinstance(entry, dict)
            and entry.get("special") is True
            and isinstance(entry.get("content"), str)
            and entry["content"].isascii()
            and not entry.get("rstrip")
            and not entry.get("single_word")
            and (not entry.get("normalized") or roberta)
            and (not entry.get("lstrip") or (roberta and entry["content"] == "<mask>"))
            for entry in entries
        )
    )


def load_serialized(tokenizer_file):
    """Load an explicit tokenizer.json, preferring TokeNicer's native BPE."""
    path = Path(tokenizer_file)
    if path.name != "tokenizer.json" or not path.is_file():
        raise ValueError("Tokenicer: expected an explicit local tokenizer.json file")
    content = path.read_bytes()
    graph = json.loads(content)
    if not isinstance(graph, dict):
        raise ValueError("Tokenicer: serialized tokenizer must be an object")
    classic_bytelevel = _has_qualified_classic_bytelevel_graph(graph)
    if classic_bytelevel or _has_qualified_qwen_graph(graph):
        from tokenicer.local_asset import load_serialized as load_tokenicer_graph

        requirements = {"require_native_bpe": True}
        if classic_bytelevel:
            requirements["require_native_pretokenization"] = True
        if requirements.keys() <= signature(load_tokenicer_graph).parameters.keys():
            try:
                return _NativeSerializedTokenizer(load_tokenicer_graph(path, **requirements))
            except (NotImplementedError, ValueError):
                # The Rust provider retains its error reporting for supported
                # profiles that this TokeNicer build cannot represent.
                pass

    from tokenizers import Tokenizer

    if normalize_legacy_metaspace(graph):
        content = json.dumps(graph, ensure_ascii=False).encode("utf-8")
    return _SerializedTokenizer(Tokenizer.from_buffer(content))


def _local_file(filename):
    path = Path(filename)
    if not path.is_file():
        raise ValueError(f"Tokenicer: expected an explicit local tokenizer file, got {filename!r}")
    return path


class _NativeByteLevelBPE:
    def __init__(self, encoder, decoder):
        self._encoder = encoder
        self._decoder = decoder

    def encode_single_piece(self, piece):
        # Latin-1 maps each raw byte to exactly one code point for PairBPE.
        return self._encoder.encode(piece.decode("latin-1"))

    def decode_str(self, ids):
        return self._decoder.decode_str(ids)


def _bind_native_bytelevel_bpe(vocabulary, ranks, byte_decoder):
    """Bind exact pair-ranked encode and ByteLevel decode using parsed BPE tables."""
    try:
        from tokenicer.engines import EngineConfig
        from tokenicer.engines._jit import native
        from tokenicer.local_asset import load_qwen_bpe as load_tokenicer_bpe
    except ImportError:
        return None

    if "require_native_bpe" not in signature(load_tokenicer_bpe).parameters:
        return None
    size = len(vocabulary)
    if not size or any(type(token_id) is not int or not 0 <= token_id < size for token_id in vocabulary.values()):
        return None

    backend = native(EngineConfig())
    pair_bpe = getattr(backend, "PairBPE", None)
    if pair_bpe is None:
        return None
    try:
        merges = array("I")
        for rank, (pair, position) in enumerate(ranks.items()):
            if len(pair) != 2 or position != rank:
                return None
            left, right = pair
            merges.extend((vocabulary[left], vocabulary[right], vocabulary[left + right]))

        byte_symbols = {byte: vocabulary[char] for char, byte in byte_decoder.items()}
        characters = array("I")
        for byte in range(256):
            symbol = byte_symbols[byte]
            characters.extend((byte, symbol, symbol))
        outputs = array("I", (token_id for token_id in range(size) for _ in range(2)))

        # Reject spellings outside the byte alphabet, including literal spaces.
        alphabet = dict.fromkeys(range(256), 256)
        alphabet.update({ord(char): byte for char, byte in byte_decoder.items()})
        blob = bytearray()
        offsets = array("I", [0])
        token_ids = array("I")
        for piece, token_id in vocabulary.items():
            blob.extend(piece.translate(alphabet).encode("latin-1"))
            offsets.append(len(blob))
            token_ids.append(token_id)

        # Each subject is already split by the checkpoint's own pattern.
        encoder = pair_bpe(merges, r"(?s:.+)", characters, outputs)
        decoder = backend.Encoder(r"(?!)", blob, offsets, token_ids)
    except (KeyError, OverflowError, ValueError):
        return None
    return _NativeByteLevelBPE(encoder, decoder)


def _named_special_tokens(config):
    tokens = [config.get(label) for label in _SPECIAL_TOKEN_FIELDS]
    tokens.extend(config.get("additional_special_tokens") or [])
    return {token["content"] if isinstance(token, dict) else token for token in tokens if token is not None}


def load_qwen_bpe(vocab_file, *, merges_file, tokenizer_config_file):
    """Load explicit Qwen2-compatible BPE assets used by the original Dream releases."""
    vocab = _local_file(vocab_file)
    merges = _local_file(merges_file)
    config_file = _local_file(tokenizer_config_file)
    config = json.loads(config_file.read_bytes())
    if (
        not isinstance(config, dict)
        or config.get("tokenizer_class") not in ("DreamTokenizer", "Qwen2Tokenizer", "Qwen2TokenizerFast")
        or not isinstance(config.get("added_tokens_decoder"), dict)
    ):
        raise ValueError("Tokenicer: expected Qwen2-compatible BPE tokenizer settings and added token IDs")
    dream = config["tokenizer_class"] == "DreamTokenizer"
    prefix = config.get("add_prefix_space")
    if prefix is None:
        prefix = False
    if (
        any(config.get(field) for field in (
            "add_bos_token", "add_eos_token", "split_special_tokens", "clean_up_tokenization_spaces",
        ))
        or config.get("errors", "replace") != "replace"
        or type(prefix) is not bool or (dream and prefix)
    ):
        raise ValueError("Tokenicer: unsupported Qwen2-compatible BPE tokenizer settings")

    added_tokens = config["added_tokens_decoder"].values()
    if (
        dream
        and _has_simple_added_tokens(added_tokens)
        and all(entry.get("normalized") is False for entry in added_tokens)
    ):
        from tokenicer.local_asset import load_qwen_bpe as load_tokenicer_bpe

        if "require_native_bpe" in signature(load_tokenicer_bpe).parameters:
            try:
                backend = load_tokenicer_bpe(
                    vocab,
                    merges_file=merges,
                    tokenizer_config_file=config_file,
                    require_native_bpe=True,
                )
                return _NativeSerializedTokenizer(backend)
            except (NotImplementedError, ValueError):
                # Keep the established explicit asset loader when TokeNicer
                # cannot run this vocabulary through its native BPE paths.
                pass

    from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
    from tokenizers.models import BPE

    backend = Tokenizer(BPE.from_file(str(vocab), str(merges)))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=prefix, use_regex=False),
    ])
    backend.decoder = decoders.ByteLevel()

    named_specials = _named_special_tokens(config)
    # The Dream reference omits only named specials during decode. Its other
    # marked tokens still round trip literally while remaining single tokens.
    for token_id, fields in sorted(config["added_tokens_decoder"].items(), key=lambda entry: int(entry[0])):
        token = fields["content"]
        special = token in named_specials or (not dream and fields.get("special", False))
        entry = AddedToken(**(fields | {"special": special}))
        add = backend.add_special_tokens if special else backend.add_tokens
        add([entry])
        if backend.token_to_id(token) != int(token_id):
            raise ValueError(f"Tokenicer: added token {token!r} does not occupy ID {token_id}")
    for token in sorted(named_specials - {fields["content"] for fields in config["added_tokens_decoder"].values()}):
        if backend.token_to_id(token) is None:
            raise ValueError(f"Tokenicer: named special token {token!r} is missing from the BPE assets")
        backend.add_special_tokens([AddedToken(token, normalized=False, special=True)])
    return _SerializedTokenizer(backend)


def load_sentencepiece(model_file, *, add_bos=False, add_eos=False, engine_config=None):
    """Load a local SentencePiece BPE or unigram model using the native engine."""
    path = _local_file(model_file)
    from .engines.config import EngineConfig
    from .engines.sentencepiece import SentencePieceProcessor

    return SentencePieceProcessor(
        model_file=path,
        add_bos=add_bos,
        add_eos=add_eos,
        engine_config=EngineConfig() if engine_config is None else engine_config,
    )


def load_tiktoken(rank_file, *, pattern, special_tokens, expected_hash=None, engine_config=None):
    """Load a local BPE rank file using an explicit pattern and special-token map."""
    path = _local_file(rank_file)
    from .engines.config import EngineConfig
    from .engines.tiktoken import Encoding, load_tiktoken_bpe

    return Encoding(
        path.stem,
        pat_str=pattern,
        mergeable_ranks=load_tiktoken_bpe(path, expected_hash),
        special_tokens=special_tokens,
        engine_config=EngineConfig() if engine_config is None else engine_config,
    )
