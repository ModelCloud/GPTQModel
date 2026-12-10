# Adapted for GPT-QModel from Tokenicer 0.0.30.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free SentencePiece engine for tokenizer ports.

This is a small port of the encoding/decoding paths of google/sentencepiece
(Apache-2.0).  It reads the checkpoint's ``tokenizer.model`` protobuf directly,
applies the precompiled normalization charsmap, and runs the same BPE or
unigram Viterbi segmentation as the C++ implementation.  It intentionally
implements only the API surface the ports use, so callers get exact token ids
without installing the ``sentencepiece`` wheel.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import _kernels
from ._batch import map_batch
from ._jit import kernels
from .config import EngineConfig
from .sentencepiece_model_pb2 import (
    BYTE,
    CONTROL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    ModelProto,
    NormalizerSpec,
    SentencePiece,
    TrainerSpec,
)


@dataclass(frozen=True)
class _Model:
    raw: bytes = b""
    proto: ModelProto | None = None
    vocab: _kernels._Vocab | None = None
    normalizer: _kernels._Normalizer | None = None
    denormalizer: _kernels._Normalizer | None = None
    encoder: _kernels._BPEEncoder | _kernels._UnigramEncoder | None = None


class SentencePieceProcessor:
    """A small, dependency-free subset of ``sentencepiece.SentencePieceProcessor``."""

    def __init__(
        self,
        model_file=None,
        model_proto=None,
        out_type=None,
        add_bos: bool = False,
        add_eos: bool = False,
        reverse: bool = False,
        emit_unk_piece: bool = False,
        enable_sampling: bool = False,
        nbest_size: int = -1,
        alpha: float = 0.1,
        num_threads: int = -1,
        return_type=None,
        *,
        engine_config: EngineConfig = EngineConfig(),
        **kwargs,
    ):
        self._model = _Model()
        self._engine_config = engine_config
        self._add_bos = add_bos
        self._add_eos = add_eos
        self._reverse = reverse
        self._emit_unk_piece = emit_unk_piece
        self._enable_sampling = enable_sampling
        self._nbest_size = nbest_size
        self._alpha = alpha
        self._num_threads = num_threads
        self._return_type = return_type if return_type is not None else (out_type if out_type is not None else int)
        if model_file is not None or model_proto is not None:
            self.Load(model_file=model_file, model_proto=model_proto)

    def Load(self, model_file=None, model_proto=None) -> None:
        if model_file is not None and model_proto is not None:
            raise ValueError("model_file and model_proto must be exclusive.")
        if model_proto is not None:
            self.LoadFromSerializedProto(model_proto)
            return
        if model_file is not None:
            self.LoadFromFile(model_file)
            return
        raise ValueError("Either model_file or model_proto must be specified.")

    def LoadFromFile(self, filename) -> None:
        with open(filename, "rb") as file:
            self.LoadFromSerializedProto(file.read())

    def LoadFromSerializedProto(self, serialized) -> None:
        if hasattr(serialized, "SerializeToString"):
            serialized = serialized.SerializeToString()
        raw = bytes(serialized)
        try:
            proto = ModelProto.FromString(raw)
        except Exception as exc:
            raise RuntimeError(f"Failed to parse SentencePiece model: {exc}") from exc
        if not proto.pieces:
            raise RuntimeError("SentencePiece model has no pieces.")
        self._load_proto(proto, raw)

    def _load_proto(self, proto: ModelProto, raw: bytes) -> None:
        impl = kernels(self._engine_config)
        vocab = impl._Vocab(proto)
        user_defined = [piece.piece.encode() for piece in proto.pieces if piece.type == USER_DEFINED]
        normalizer = impl._Normalizer(proto.normalizer_spec, proto.trainer_spec, user_defined)
        denormalizer = (
            impl._Normalizer(proto.denormalizer_spec, proto.trainer_spec)
            if proto.denormalizer_spec.precompiled_charsmap
            else None
        )
        model_type = proto.trainer_spec.model_type
        if model_type == 2:
            encoder = impl._BPEEncoder(vocab)
        elif model_type == 1:
            encoder = impl._UnigramEncoder(vocab)
        else:
            raise RuntimeError(f"unsupported SentencePiece model type {model_type}")
        self._model = _Model(raw, proto, vocab, normalizer, denormalizer, encoder)

    def serialized_model_proto(self) -> bytes:
        return self._model.raw

    def GetPieceSize(self) -> int:
        vocab = self._model.vocab
        return len(vocab.pieces) if vocab is not None else 0

    piece_size = GetPieceSize
    vocab_size = GetPieceSize
    get_piece_size = GetPieceSize

    def GetScore(self, index: int) -> float:
        return self._model.vocab.scores[index]

    get_score = GetScore

    def PieceToId(self, piece) -> int:
        if isinstance(piece, bytes):
            piece = piece.decode("utf-8", "replace")
        vocab = self._model.vocab
        return vocab.piece_to_id.get(piece, vocab.unk_id)

    piece_to_id = PieceToId

    def IdToPiece(self, index: int) -> str:
        pieces = self._model.vocab.pieces
        if index < 0 or index >= len(pieces):
            return ""
        return pieces[index].piece

    id_to_piece = IdToPiece

    def unk_id(self) -> int:
        return self._model.proto.trainer_spec.unk_id

    def bos_id(self) -> int:
        return self._model.proto.trainer_spec.bos_id

    def eos_id(self) -> int:
        return self._model.proto.trainer_spec.eos_id

    def pad_id(self) -> int:
        return self._model.proto.trainer_spec.pad_id

    def IsUnknown(self, index: int) -> bool:
        return self._model.vocab.types[index] == UNKNOWN

    def IsControl(self, index: int) -> bool:
        return self._model.vocab.types[index] == CONTROL

    def IsUnused(self, index: int) -> bool:
        return self._model.vocab.types[index] == UNUSED

    def IsByte(self, index: int) -> bool:
        return self._model.vocab.types[index] == BYTE

    def Normalize(self, text: str, with_offsets=None) -> str:
        if with_offsets:
            raise NotImplementedError("Normalize(with_offsets=True) is not implemented")
        normalize = self._model.normalizer.normalize
        if isinstance(text, list):
            return [normalize(item).decode("utf-8", "replace") for item in text]
        return normalize(text).decode("utf-8", "replace")

    def _encode_result(self, model, text: str, as_pieces: bool, emit_unk: bool) -> list:
        normalized = model.normalizer.normalize(text)
        if not as_pieces:
            return model.encoder.encode_ids(normalized)
        result = model.encoder.encode(normalized)
        byte_fallback = model.proto.trainer_spec.byte_fallback
        output = []
        unk_id = model.vocab.unk_id
        unknown = bytearray()
        for piece, piece_id in result:
            if piece_id == unk_id:
                if byte_fallback:
                    output.extend(model.vocab.byte_pieces[byte] for byte in piece)
                else:
                    unknown.extend(piece)
                continue
            if unknown:
                output.append(model.vocab.pieces[unk_id].piece if emit_unk else unknown.decode("utf-8", "replace"))
                unknown.clear()
            output.append(piece.decode("utf-8", "replace"))
        if unknown:
            output.append(model.vocab.pieces[unk_id].piece if emit_unk else unknown.decode("utf-8", "replace"))
        return output

    def encode(self, text: str, out_type=None, **kwargs) -> list:
        model = self._model
        if isinstance(text, list):
            return map_batch(lambda item: self._encode(model, item, out_type, kwargs), text,
                             kwargs.get("num_threads", self._num_threads), auto_parallel=True)
        return self._encode(model, text, out_type, kwargs)

    def _encode(self, model, text, out_type, kwargs):
        out_type = self._return_type if out_type is None else out_type
        if kwargs.get("enable_sampling", self._enable_sampling):
            raise NotImplementedError("SentencePiece sampling is not implemented")
        if isinstance(text, list):
            return [self._encode(model, item, out_type, kwargs) for item in text]
        add_bos = kwargs.get("add_bos", self._add_bos)
        add_eos = kwargs.get("add_eos", self._add_eos)
        reverse = kwargs.get("reverse", self._reverse)
        as_pieces = out_type in (str, bytes)
        result = self._encode_result(model, text, as_pieces, kwargs.get("emit_unk_piece", self._emit_unk_piece))
        if reverse:
            result.reverse()
        if add_bos:
            bos = model.proto.trainer_spec.bos_id
            if not 0 <= bos < len(model.vocab.pieces) or model.vocab.types[bos] != CONTROL:
                raise ValueError("BOS token is not defined as a control symbol in this model")
            result = [model.vocab.pieces[bos].piece if as_pieces else bos] + result
        if add_eos:
            eos = model.proto.trainer_spec.eos_id
            if not 0 <= eos < len(model.vocab.pieces) or model.vocab.types[eos] != CONTROL:
                raise ValueError("EOS token is not defined as a control symbol in this model")
            result.append(model.vocab.pieces[eos].piece if as_pieces else eos)
        if out_type is bytes:
            return [item.encode("utf-8") for item in result]
        return result

    def EncodeAsIds(self, text: str, **kwargs) -> list[int]:
        return self.encode(text, out_type=int, **kwargs)

    def EncodeAsPieces(self, text: str, **kwargs) -> list[str]:
        return self.encode(text, out_type=str, **kwargs)

    def DecodePieces(self, pieces) -> str:
        return self._decode_pieces(self._model, pieces)

    def _decode_pieces(self, model, pieces):
        pieces = [piece.decode("utf-8", "replace") if isinstance(piece, bytes) else piece for piece in pieces]
        return self._decode_ids(model, [model.vocab.piece_to_id.get(p, model.vocab.unk_id) for p in pieces], pieces)

    def DecodeIds(self, ids) -> str:
        return self._decode_ids(self._model, list(ids))

    def decode(self, tokens, **kwargs) -> str:
        model = self._model
        if isinstance(tokens, list) and tokens and isinstance(tokens[0], list):
            return map_batch(lambda item: self._decode(model, item), tokens,
                             kwargs.get("num_threads", self._num_threads), auto_parallel=False)
        return self._decode(model, tokens)

    def _decode(self, model, tokens):
        if isinstance(tokens, int):
            tokens = [tokens]
        if not tokens:
            return ""
        if isinstance(tokens[0], list):
            return [self._decode(model, item) for item in tokens]
        if isinstance(tokens[0], (str, bytes)):
            return self._decode_pieces(model, tokens)
        return self._decode_ids(model, list(tokens))

    def _decode_ids(self, model, ids: list[int], surfaces: list[str] | None = None) -> str:
        return model.vocab.decode_ids(ids, surfaces, model.denormalizer)

    def __len__(self) -> int:
        return self.GetPieceSize()

    def __getitem__(self, piece) -> int:
        return self.PieceToId(piece)

    def __getstate__(self):
        return {
            "model_proto": self._model.raw or None, "out_type": self._return_type,
            "add_bos": self._add_bos, "add_eos": self._add_eos, "reverse": self._reverse,
            "emit_unk_piece": self._emit_unk_piece, "enable_sampling": self._enable_sampling,
            "nbest_size": self._nbest_size, "alpha": self._alpha, "num_threads": self._num_threads,
            "engine_config": self._engine_config,
        }

    def __setstate__(self, state):
        self.__init__(**state)


__all__ = [
    "ModelProto",
    "NormalizerSpec",
    "SentencePiece",
    "SentencePieceProcessor",
    "TrainerSpec",
]
