# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone PLaMo 3 tokenizer with scored vocabulary DP segmentation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pcre

from gptqmodel_torch.hub import CHAT_TEMPLATE_DIR, snapshot_download
from gptqmodel_torch.runtime.tokenization import AddedToken, PythonBackend


_CONTROL_SPAN = pcre.compile(r"<\|plamo:[^\s|]{1,64}\|>")
_BYTE_TOKEN = pcre.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_SCORE_UNIT = 10000
_FALLBACK_COST = 10_000_000
_DEFAULT_UNK = "<|plamo:unk|>"
_DEFAULT_BOS = "<|plamo:bos|>"
_DEFAULT_EOS = "<|plamo:eos|>"
_DEFAULT_PAD = "<|plamo:pad|>"
_SETTING_KEYS = (
    "add_bos_token",
    "add_eos_token",
    "break_around_repeated_chars_threshold",
    "break_around_consecutive_spaces_threshold",
    "padding_side",
    "model_max_length",
    "clean_up_tokenization_spaces",
    "truncation_side",
)
_SPECIAL_KEYS = (
    "unk_token",
    "bos_token",
    "eos_token",
    "pad_token",
    "extra_special_tokens",
    "additional_special_tokens",
)


def _parse_vocab_rows(rows: Any) -> list[tuple[str, float | None, str | None]]:
    if not isinstance(rows, list):
        raise ValueError("PLaMo 3 vocabulary must be an ordered list of rows")
    entries: list[tuple[str, float | None, str | None]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or not (2 <= len(row) <= 3):
            raise ValueError(
                f"tokenizer.jsonl row {index} must be [token, score, category?]"
            )
        token = row[0]
        if not isinstance(token, str):
            raise ValueError(f"tokenizer.jsonl row {index} token must be a string")
        if token in seen:
            raise ValueError(f"Duplicate tokenizer token {token!r}")
        seen.add(token)
        score = row[1]
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(
                    f"tokenizer.jsonl row {index} score must be a number or null"
                )
            score = float(score)
        category = row[2] if len(row) == 3 else None
        if category is not None and not isinstance(category, str):
            raise ValueError(
                f"tokenizer.jsonl row {index} category must be a string or null"
            )
        entries.append((token, score, category))
    return entries


def _read_json_file(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl_vocab(path: Path) -> list[list[Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} line {line_number}: {error}"
                ) from error
    return rows


class Plamo3Tokenizer(PythonBackend):
    """PLaMo 3 text tokenizer backed by a scored tokenizer.jsonl vocabulary."""

    vocab_files_names = {"vocab_file": "tokenizer.jsonl"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file: str | os.PathLike | None = None,
        tokenizer_config_file: str | os.PathLike | None = None,
        special_tokens_map_file: str | os.PathLike | None = None,
        *,
        vocab: list[Any] | None = None,
        settings: dict[str, Any] | None = None,
        special: dict[str, Any] | None = None,
        added_tokens_decoder: dict[Any, Any] | None = None,
        **kwargs,
    ):
        loaded_settings: dict[str, Any] = {}
        loaded_special: dict[str, Any] = {}
        loaded_decoder: dict[Any, Any] = {}
        rows = vocab

        if vocab_file is not None:
            source = Path(vocab_file)
            if not source.is_file():
                raise FileNotFoundError(f"PLaMo 3 vocabulary file not found: {source}")
            if source.name.endswith(".jsonl"):
                if rows is None:
                    rows = _read_jsonl_vocab(source)
            else:
                payload = _read_json_file(source)
                if not isinstance(payload, dict) or "vocab" not in payload:
                    raise ValueError(
                        f"{source} is neither tokenizer.jsonl nor a PLaMo 3 bundle"
                    )
                if rows is None:
                    rows = payload["vocab"]
                if isinstance(payload.get("settings"), dict):
                    loaded_settings.update(payload["settings"])
                if isinstance(payload.get("special"), dict):
                    loaded_special.update(payload["special"])
                if isinstance(payload.get("added_tokens_decoder"), dict):
                    loaded_decoder.update(payload["added_tokens_decoder"])

        if tokenizer_config_file is not None:
            config = _read_json_file(Path(tokenizer_config_file))
            if not isinstance(config, dict):
                raise ValueError("tokenizer_config.json must be a JSON object")
            for key in _SETTING_KEYS:
                if key in config:
                    loaded_settings[key] = config[key]
            for key in _SPECIAL_KEYS:
                if key in config:
                    loaded_special[key] = config[key]
            for key, value in config.items():
                if key.endswith("_token") and key not in loaded_special:
                    loaded_special[key] = value
            if "tokenizer_class" in config and "tokenizer_class" not in loaded_settings:
                loaded_settings["tokenizer_class"] = config["tokenizer_class"]
            if "chat_template" in config and "chat_template" not in kwargs:
                kwargs["chat_template"] = config["chat_template"]
            if isinstance(config.get("added_tokens_decoder"), dict):
                loaded_decoder.update(config["added_tokens_decoder"])

        if special_tokens_map_file is not None:
            special_map = _read_json_file(Path(special_tokens_map_file))
            if not isinstance(special_map, dict):
                raise ValueError("special_tokens_map.json must be a JSON object")
            for key in _SPECIAL_KEYS:
                if key in special_map:
                    loaded_special[key] = special_map[key]
            for key, value in special_map.items():
                if key.endswith("_token") and key not in loaded_special:
                    loaded_special[key] = value

        if settings:
            loaded_settings.update(settings)
        if special:
            loaded_special.update(special)
        if added_tokens_decoder is not None:
            loaded_decoder.update(added_tokens_decoder)

        # Explicit caller keyword arguments win over files and bundle metadata.
        for key in _SETTING_KEYS:
            if key in kwargs:
                loaded_settings[key] = kwargs.pop(key)
        for key in _SPECIAL_KEYS:
            if key in kwargs:
                loaded_special[key] = kwargs.pop(key)
        for key in list(kwargs):
            if key.endswith("_token"):
                loaded_special[key] = kwargs.pop(key)
        if "tokenizer_class" in kwargs:
            loaded_settings["tokenizer_class"] = kwargs.pop("tokenizer_class")
        if "added_tokens_decoder" in kwargs:
            loaded_decoder.update(kwargs.pop("added_tokens_decoder"))
        if rows is None:
            raise ValueError("PLaMo 3 tokenizer requires a vocabulary")

        self._entries = _parse_vocab_rows(rows)
        self._vocab: dict[str, int] = {}
        self._id_to_token: list[str] = []
        self._scores: dict[str, float | None] = {}
        self._piece_scores: dict[str, int] = {}
        self._byte_tokens: dict[int, str] = {}
        self._byte_values: dict[str, int] = {}
        self._max_piece_length = 1

        for index, (token, score, category) in enumerate(self._entries):
            self._vocab[token] = index
            self._id_to_token.append(token)
            self._scores[token] = score

        byte_values: set[int] = set()
        for token, score, category in self._entries:
            match = _BYTE_TOKEN.match(token)
            is_byte = category == "BYTE" or match is not None
            if category == "BYTE" and match is None:
                raise ValueError(
                    f"BYTE token {token!r} must have the form <0xHH>"
                )
            if is_byte:
                if match is None:
                    raise ValueError(
                        f"BYTE token {token!r} must have the form <0xHH>"
                    )
                value = int(match.group(1), 16)
                if value in byte_values:
                    raise ValueError(f"Duplicate BYTE token value 0x{value:02X}")
                byte_values.add(value)
                self._byte_tokens[value] = token
                self._byte_values[token] = value
            elif score is not None and math.isfinite(score):
                self._piece_scores[token] = int(round(score * _SCORE_UNIT))
                self._max_piece_length = max(
                    self._max_piece_length, len(token)
                )
        if len(byte_values) != 256:
            missing = sorted(set(range(256)) - byte_values)
            raise ValueError(
                "PLaMo 3 vocabulary must cover all 256 BYTE tokens; "
                f"missing {missing[:8]!r}"
            )

        self.add_bos_token = bool(loaded_settings.get("add_bos_token", False))
        self.add_eos_token = bool(loaded_settings.get("add_eos_token", False))
        self.break_around_repeated_chars_threshold = loaded_settings.get(
            "break_around_repeated_chars_threshold"
        )
        self.break_around_consecutive_spaces_threshold = loaded_settings.get(
            "break_around_consecutive_spaces_threshold"
        )

        special_tokens = self._resolve_special_tokens(loaded_special)
        super_kwargs: dict[str, Any] = {
            "unk_token": special_tokens["unk_token"],
            "bos_token": special_tokens["bos_token"],
            "eos_token": special_tokens["eos_token"],
            "pad_token": special_tokens["pad_token"],
            "extra_special_tokens": special_tokens["extra_special_tokens"],
        }
        for key, value in special_tokens.items():
            if key not in super_kwargs:
                super_kwargs[key] = value
        for key in ("padding_side", "model_max_length", "clean_up_tokenization_spaces", "truncation_side"):
            if key in loaded_settings and loaded_settings[key] is not None:
                super_kwargs[key] = loaded_settings[key]
        if kwargs.get("chat_template") is not None:
            super_kwargs["chat_template"] = kwargs.pop("chat_template")
        if loaded_decoder:
            decoder: dict[int, AddedToken] = {}
            for index, token in loaded_decoder.items():
                if isinstance(token, AddedToken):
                    decoder[int(index)] = token
                elif isinstance(token, dict):
                    values = dict(token)
                    values.pop("__type", None)
                    decoder[int(index)] = AddedToken(**values)
                else:
                    decoder[int(index)] = AddedToken(str(token))
            super_kwargs["added_tokens_decoder"] = decoder

        super().__init__(**super_kwargs)

        self.init_kwargs.update(
            {
                "add_bos_token": self.add_bos_token,
                "add_eos_token": self.add_eos_token,
                "break_around_repeated_chars_threshold": self.break_around_repeated_chars_threshold,
                "break_around_consecutive_spaces_threshold": self.break_around_consecutive_spaces_threshold,
            }
        )

    def _resolve_special_tokens(self, values: dict[str, Any]) -> dict[str, Any]:
        result = {
            "unk_token": _DEFAULT_UNK,
            "bos_token": _DEFAULT_BOS,
            "eos_token": _DEFAULT_EOS,
            "pad_token": _DEFAULT_PAD,
        }
        extra: Any = []

        def normalize_special(value: Any) -> Any:
            if isinstance(value, dict) and "content" in value:
                return str(value["content"])
            if value is not None and not isinstance(value, str):
                return str(value)
            return value

        def normalize_token_collection(value: Any) -> Any:
            if value is None:
                return []
            if isinstance(value, dict):
                return {
                    name: normalize_special(token)
                    for name, token in value.items()
                }
            if isinstance(value, (list, tuple)):
                return [normalize_special(token) for token in value]
            raise ValueError("special token collections must be lists or mappings")

        for key in ("unk_token", "bos_token", "eos_token", "pad_token"):
            if key in values:
                result[key] = normalize_special(values[key])
        if "extra_special_tokens" in values:
            extra = normalize_token_collection(values["extra_special_tokens"])
        elif "additional_special_tokens" in values:
            extra = normalize_token_collection(values["additional_special_tokens"])
        result["extra_special_tokens"] = extra
        for key, value in values.items():
            if key in result or key in {
                "extra_special_tokens",
                "additional_special_tokens",
            }:
                continue
            if key.endswith("_token"):
                result[key] = normalize_special(value)
        return result

    @property
    def vocab_size(self) -> int:
        return len(self._entries)

    def get_vocab(self) -> dict[str, int]:
        vocab = dict(self._vocab)
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _convert_token_to_id(self, token: str) -> int:
        added = self.added_tokens_encoder.get(token)
        if added is not None:
            return added
        return self._vocab.get(token, 0)

    def _convert_id_to_token(self, index: int) -> str:
        added = self.added_tokens_decoder.get(index)
        if added is not None:
            return added.content
        if 0 <= index < len(self._id_to_token):
            return self._id_to_token[index]
        return self.unk_token if self.unk_token is not None else ""

    def token_to_score(self, token: str) -> float | None:
        return self._scores.get(token)

    def _split_control_spans(self, text: str) -> list[tuple[bool, str]]:
        pieces: list[tuple[bool, str]] = []
        last = 0
        for match in _CONTROL_SPAN.finditer(text):
            if match.start() > last:
                pieces.append((False, text[last : match.start()]))
            pieces.append((True, match.group(0)))
            last = match.end()
        if last < len(text):
            pieces.append((False, text[last:]))
        return pieces

    def _split_runs(self, text: str) -> list[str]:
        repeated = self.break_around_repeated_chars_threshold
        spaces = self.break_around_consecutive_spaces_threshold
        repeated = repeated if isinstance(repeated, int) and repeated > 0 else None
        spaces = spaces if isinstance(spaces, int) and spaces > 0 else None
        if repeated is None and spaces is None:
            return [text] if text else []
        pieces: list[str] = []
        start = 0
        index = 0
        length = len(text)
        while index < length:
            character = text[index]
            end = index + 1
            while end < length and text[end] == character:
                end += 1
            run_length = end - index
            isolated = (
                repeated is not None and run_length >= repeated
            ) or (
                character == " " and spaces is not None and run_length >= spaces
            )
            if isolated:
                if start < index:
                    pieces.append(text[start:index])
                pieces.append(text[index:end])
                start = end
            index = end
        if start < length:
            pieces.append(text[start:])
        return pieces

    def _byte_tokens_for_character(self, character: str) -> list[str]:
        return [
            self._byte_tokens[byte]
            for byte in character.encode("utf-8")
        ]

    def _segment(self, text: str) -> list[str]:
        length = len(text)
        if length == 0:
            return []
        best_score = [0] * (length + 1)
        choice_token: list[str | None] = [None] * (length + 1)
        choice_next: list[int] = [0] * (length + 1)
        choice_fallback = [False] * (length + 1)
        for index in range(length - 1, -1, -1):
            best: int | None = None
            best_length = 0
            best_piece: str | None = None
            best_next = index + 1
            best_fallback = True
            upper = min(length, index + self._max_piece_length)
            for end in range(upper, index, -1):
                piece = text[index:end]
                score = self._piece_scores.get(piece)
                if score is None:
                    continue
                candidate = score + best_score[end]
                piece_length = end - index
                if (
                    best is None
                    or candidate > best
                    or (candidate == best and piece_length > best_length)
                ):
                    best = candidate
                    best_length = piece_length
                    best_piece = piece
                    best_next = end
                    best_fallback = False
            fallback_candidate = -_FALLBACK_COST + best_score[index + 1]
            if (
                best is None
                or fallback_candidate > best
                or (
                    fallback_candidate == best
                    and best_length < 1
                )
            ):
                best = fallback_candidate
                best_length = 1
                best_piece = None
                best_next = index + 1
                best_fallback = True
            best_score[index] = best
            choice_token[index] = best_piece
            choice_next[index] = best_next
            choice_fallback[index] = best_fallback

        tokens: list[str] = []
        index = 0
        while index < length:
            if choice_fallback[index]:
                tokens.extend(self._byte_tokens_for_character(text[index]))
            else:
                tokens.append(choice_token[index])
            index = choice_next[index]
        return tokens

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        tokens: list[str] = []
        for is_control, part in self._split_control_spans(text):
            if is_control:
                tokens.extend(self._segment(part))
                continue
            for chunk in self._split_runs(part):
                tokens.extend(self._segment(chunk))
        return tokens

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        buffer = bytearray()
        for token in tokens:
            value = self._byte_values.get(token)
            if value is not None:
                buffer.append(value)
            else:
                buffer.extend(token.encode("utf-8"))
        return bytes(buffer).decode("utf-8", errors="replace")

    def build_inputs_with_special_tokens(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
    ) -> list[int]:
        ids = list(token_ids_0)
        if token_ids_1 is not None:
            ids.extend(token_ids_1)
        prefix, suffix = self._special_token_affixes(ids)
        return prefix + ids + suffix

    def _special_token_affixes(self, ids: list[int]) -> tuple[list[int], list[int]]:
        bos_id = self.bos_token_id
        eos_id = self.eos_token_id
        prefix = [bos_id] if self.add_bos_token and bos_id is not None and ids[:1] != [bos_id] else []
        tail = ids or prefix
        suffix = [eos_id] if self.add_eos_token and eos_id is not None and tail[-1:] != [eos_id] else []
        return prefix, suffix

    def get_special_tokens_mask(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]:
        if already_has_special_tokens:
            return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens=True)
        ids = token_ids_0 + (token_ids_1 or [])
        prefix, suffix = self._special_token_affixes(ids)
        return [1] * len(prefix) + [0] * len(ids) + [1] * len(suffix)

    def create_token_type_ids_from_sequences(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
    ) -> list[int]:
        if token_ids_1 is None or self.token_type_ids_pattern != "bert_style" or not self.token_type_ids_include_special_tokens:
            return super().create_token_type_ids_from_sequences(token_ids_0, token_ids_1)
        prefix, suffix = self._special_token_affixes(token_ids_0 + token_ids_1)
        return [0] * (len(prefix) + len(token_ids_0)) + [1] * (len(token_ids_1) + len(suffix))

    def save_vocabulary(
        self,
        save_directory: str,
        filename_prefix: str | None = None,
    ) -> tuple[str, ...]:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        prefix = f"{filename_prefix}-" if filename_prefix else ""
        path = directory / f"{prefix}tokenizer.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for token, score, category in self._entries:
                row = [token, score]
                if category is not None:
                    row.append(category)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return (str(path),)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        *inputs,
        cache_dir=None,
        force_download=False,
        local_files_only=False,
        token=None,
        revision="main",
        trust_remote_code=False,
        **kwargs,
    ):
        if inputs:
            raise ValueError("Plamo3Tokenizer.from_pretrained accepts keyword arguments only")
        path = Path(pretrained_model_name_or_path)
        subfolder = kwargs.pop("subfolder", None)
        if not path.exists() and not path.is_absolute() and kwargs.get("vocab_file") is None:
            filenames = [
                "tokenizer.jsonl",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "chat_template.jinja",
                f"{CHAT_TEMPLATE_DIR}/*.jinja",
                "chat_templates/*.jinja",
            ]
            path = Path(snapshot_download(
                str(pretrained_model_name_or_path),
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
                allow_patterns=[f"{subfolder}/{name}" if subfolder else name for name in filenames],
            ))
        if subfolder:
            path = path / subfolder
        bundle_settings: dict[str, Any] = {}
        bundle_special: dict[str, Any] = {}
        rows: list[Any] | None = None
        config_file: Path | None = None
        special_file: Path | None = None
        added_file: Path | None = None

        explicit_vocab = kwargs.pop("vocab_file", None)
        if explicit_vocab is not None:
            vocab_path = Path(explicit_vocab)
            if vocab_path.suffix == ".jsonl":
                rows = _read_jsonl_vocab(vocab_path)
            else:
                payload = _read_json_file(vocab_path)
                if isinstance(payload, dict) and "vocab" in payload:
                    rows = payload["vocab"]
                    bundle_settings.update(payload.get("settings") or {})
                    bundle_special.update(payload.get("special") or {})
                else:
                    raise ValueError(
                        f"{vocab_path} is not a PLaMo 3 tokenizer vocabulary"
                    )
        elif path.is_file():
            if path.name.endswith(".jsonl"):
                rows = _read_jsonl_vocab(path)
            else:
                payload = _read_json_file(path)
                if not isinstance(payload, dict) or "vocab" not in payload:
                    raise ValueError(
                        f"{path} is not a PLaMo 3 tokenizer bundle"
                    )
                rows = payload["vocab"]
                bundle_settings.update(payload.get("settings") or {})
                bundle_special.update(payload.get("special") or {})
            tokenizer_dir = path.parent
            config_path = tokenizer_dir / "tokenizer_config.json"
            if config_path.is_file():
                config_file = config_path
            special_path = tokenizer_dir / "special_tokens_map.json"
            if special_path.is_file():
                special_file = special_path
            added_path = tokenizer_dir / "added_tokens.json"
            if added_path.is_file():
                added_file = added_path
        else:
            if not path.is_dir():
                raise FileNotFoundError(
                    f"PLaMo 3 tokenizer path not found: {path}"
                )
            vocab_jsonl = path / "tokenizer.jsonl"
            vocab_bundle = path / "tokenizer.json"
            if vocab_jsonl.is_file():
                rows = _read_jsonl_vocab(vocab_jsonl)
            elif vocab_bundle.is_file():
                payload = _read_json_file(vocab_bundle)
                if not isinstance(payload, dict) or "vocab" not in payload:
                    raise ValueError(
                        f"{vocab_bundle} is not a PLaMo 3 tokenizer bundle"
                    )
                rows = payload["vocab"]
                bundle_settings.update(payload.get("settings") or {})
                bundle_special.update(payload.get("special") or {})
            else:
                raise FileNotFoundError(
                    f"No tokenizer.jsonl or PLaMo 3 tokenizer.json in {path}"
                )
            config_path = path / "tokenizer_config.json"
            if config_path.is_file():
                config_file = config_path
            special_path = path / "special_tokens_map.json"
            if special_path.is_file():
                special_file = special_path
            added_path = path / "added_tokens.json"
            if added_path.is_file():
                added_file = added_path
        if explicit_vocab is not None:
            tokenizer_dir = Path(explicit_vocab).parent
            if config_file is None:
                config_path = tokenizer_dir / "tokenizer_config.json"
                if config_path.is_file():
                    config_file = config_path
            if special_file is None:
                special_path = tokenizer_dir / "special_tokens_map.json"
                if special_path.is_file():
                    special_file = special_path
            if added_file is None:
                added_path = tokenizer_dir / "added_tokens.json"
                if added_path.is_file():
                    added_file = added_path

        if rows is None:
            raise ValueError("PLaMo 3 tokenizer vocabulary could not be resolved")

        init_kwargs: dict[str, Any] = {
            "vocab": rows,
            "settings": bundle_settings,
            "special": bundle_special,
        }
        if config_file is not None:
            init_kwargs["tokenizer_config_file"] = str(config_file)
        if special_file is not None:
            init_kwargs["special_tokens_map_file"] = str(special_file)
        directory = path if path.is_dir() else path.parent
        if "chat_template" not in kwargs:
            chat_template = None
            if config_file is not None:
                config_payload = _read_json_file(config_file)
                if isinstance(config_payload, dict):
                    chat_template = config_payload.get("chat_template")
            template_file = directory / "chat_template.jinja"
            if chat_template is None and template_file.is_file():
                chat_template = template_file.read_text(encoding="utf-8")
            templates = {
                file.stem: file.read_text(encoding="utf-8")
                for template_dir in ("chat_templates", CHAT_TEMPLATE_DIR)
                for file in sorted((directory / template_dir).glob("*.jinja"))
            }
            if templates:
                if isinstance(chat_template, dict):
                    templates = {**chat_template, **templates}
                elif chat_template is not None:
                    templates.setdefault("default", chat_template)
                chat_template = templates
            if chat_template is not None:
                init_kwargs["chat_template"] = chat_template
        if added_file is not None and "added_tokens_decoder" not in kwargs:
            added_map = _read_json_file(added_file)
            if isinstance(added_map, dict):
                existing_tokens = set()
                if config_file is not None:
                    config_payload = _read_json_file(config_file)
                    if isinstance(config_payload, dict):
                        existing = config_payload.get("added_tokens_decoder") or {}
                        if isinstance(existing, dict):
                            for value in existing.values():
                                if isinstance(value, dict):
                                    existing_tokens.add(str(value.get("content")))
                                elif isinstance(value, str):
                                    existing_tokens.add(value)
                init_kwargs["added_tokens_decoder"] = {
                    int(index): {
                        "content": token,
                        "lstrip": False,
                        "rstrip": False,
                        "single_word": False,
                        "normalized": True,
                        "special": False,
                    }
                    for token, index in added_map.items()
                    if token not in existing_tokens
                }
        init_kwargs.update(kwargs)
        return cls(**init_kwargs)

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        legacy_format: bool | None = None,
        filename_prefix: str | None = None,
        push_to_hub: bool = False,
        **kwargs,
    ):
        files = super().save_pretrained(
            save_directory,
            legacy_format=legacy_format,
            filename_prefix=filename_prefix,
            push_to_hub=push_to_hub,
            **kwargs,
        )
        directory = Path(save_directory)
        prefix = f"{filename_prefix}-" if filename_prefix else ""
        config_path = directory / f"{prefix}tokenizer_config.json"
        if config_path.is_file():
            config = _read_json_file(config_path)
            config["add_bos_token"] = self.add_bos_token
            config["add_eos_token"] = self.add_eos_token
            config["break_around_repeated_chars_threshold"] = (
                self.break_around_repeated_chars_threshold
            )
            config["break_around_consecutive_spaces_threshold"] = (
                self.break_around_consecutive_spaces_threshold
            )
            config["padding_side"] = self.padding_side
            config["truncation_side"] = self.truncation_side
            config["model_max_length"] = self.model_max_length
            config["clean_up_tokenization_spaces"] = (
                self.clean_up_tokenization_spaces
            )
            config["tokenizer_class"] = self.__class__.__name__
            config_path.write_text(
                json.dumps(config, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        special_map = dict(self.special_tokens_map)
        extra = list(self.extra_special_tokens)
        if extra:
            special_map["additional_special_tokens"] = extra
        special_path = directory / f"{prefix}special_tokens_map.json"
        special_path.write_text(
            json.dumps(special_map, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        files = tuple(files)
        if str(special_path) not in files:
            files = files + (str(special_path),)
        return files


__all__ = ["Plamo3Tokenizer"]
