# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenization for Intern-S2-Mobius.

The tokenizer keeps the Intern-S1 public name for checkpoint compatibility.
It reuses the package-owned byte-BPE and SentencePiece primitives while
assigning the Mobius domain vocabularies their fixed release offsets.
"""

from __future__ import annotations

import json
import os
import unicodedata
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Union

import pcre

from gptqmodel_torch.tokenization import SentencePieceProcessor
from gptqmodel_torch.tokenization.bpe import bytes_to_unicode, get_pairs

from ..interns1.tokenization_interns1 import (
    PRETOKENIZE_REGEX,
    InternS1CheckModuleMixin,
    SmilesCheckModule,
)
from ..runtime import AddedToken, PreTrainedTokenizer, TextInput, logging


logger = logging.get_logger(__name__)


VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "merges_file": "merges.txt",
    "sp_model_SMILES": "tokenizer_SMILES.model",
    "sp_model_protein": "tokenizer_protein.model",
    "sp_model_nucleotide": "tokenizer_nucleotide.model",
}

_DOMAIN_MARKERS = {
    "<SMILES>": 248094,
    "</SMILES>": 248095,
    "<protein>": 248096,
    "</protein>": 248097,
    "<dna>": 248098,
    "</dna>": 248099,
    "<rna>": 248100,
    "</rna>": 248101,
}

_DOMAIN_OFFSETS = {
    "tokenizer_SMILES": 248102,
    "tokenizer_protein": 249126,
    "tokenizer_nucleotide": 250150,
}

_MULTIMODAL_TOKENS = {
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|image_pad|>": 248056,
    "<|video_pad|>": 248057,
}

_AUTO_SMILES_BEGIN = "<SMILES_AUTO_DETECT>"
_AUTO_SMILES_END = "</SMILES_AUTO_DETECT>"
_AUTO_PROTEIN_BEGIN = "<protein_AUTO_DETECT>"
_AUTO_PROTEIN_END = "</protein_AUTO_DETECT>"
_AUTO_NUCLEOTIDE_BEGIN = "<nucleotide_AUTO_DETECT>"
_AUTO_NUCLEOTIDE_END = "</nucleotide_AUTO_DETECT>"


class ProteinCheckModule(InternS1CheckModuleMixin):
    """Detect uppercase protein runs, excluding pure nucleotide alphabets."""

    def __init__(self, *, min_length: int = 27):
        super().__init__(min_length=min_length)
        self.auto_detect_token = [_AUTO_PROTEIN_BEGIN, _AUTO_PROTEIN_END]
        self.truncation = True

    def _build_regex(self):
        return pcre.compile(r"([A-Z]{" + str(self.min_length) + r",})")

    def check_legitimacy(self, candidate: str) -> bool:
        return not set(candidate).issubset(set("ATCGU"))


class NucleotideCheckModule(InternS1CheckModuleMixin):
    """Detect long A/T/C/G/U runs as nucleotide sequences."""

    def __init__(self, *, min_length: int = 27):
        super().__init__(min_length=min_length)
        self.auto_detect_token = [_AUTO_NUCLEOTIDE_BEGIN, _AUTO_NUCLEOTIDE_END]
        self.truncation = True

    def _build_regex(self):
        return pcre.compile(r"([ATCGU]{" + str(self.min_length) + r",})")

    def check_legitimacy(self, candidate: str) -> bool:
        return True


def _resolve_domain_assets(
    vocab_file: str,
    kwargs: dict,
    names: tuple[str, ...],
    canonical: str,
    directory_tokens: tuple[str, ...],
) -> str:
    for name in names:
        value = kwargs.pop(name, None)
        if value:
            return os.fspath(value)
    directory = os.path.dirname(vocab_file) if vocab_file else ""
    candidate = os.path.join(directory, canonical)
    if os.path.isfile(candidate):
        return candidate
    if os.path.isdir(directory):
        for filename in sorted(os.listdir(directory)):
            lowered = filename.lower()
            if lowered.endswith((".model", ".spm")) and any(token in lowered for token in directory_tokens):
                return os.path.join(directory, filename)
    raise RuntimeError(f"Missing required Intern-S2-Mobius tokenizer asset: {canonical}")


class InternS1Tokenizer(PreTrainedTokenizer):
    """Intern-S2-Mobius tokenizer exposed under the Intern-S1 compatibility name."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        merges_file,
        sp_model_SMILES=None,
        sp_model_protein=None,
        sp_model_nucleotide=None,
        errors="replace",
        unk_token="<|endoftext|>",
        bos_token=None,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        clean_up_tokenization_spaces=False,
        split_special_tokens=False,
        special_tokens_pattern="none",
        **kwargs,
    ):
        asset_kwargs = dict(kwargs)
        smiles_path = _resolve_domain_assets(
            vocab_file,
            {"sp_model_SMILES": sp_model_SMILES, "tokenizer_SMILES": asset_kwargs.pop("tokenizer_SMILES", None),
             "smiles_file": asset_kwargs.pop("smiles_file", None)},
            ("sp_model_SMILES", "tokenizer_SMILES", "smiles_file"),
            VOCAB_FILES_NAMES["sp_model_SMILES"],
            ("smiles",),
        )
        protein_path = _resolve_domain_assets(
            vocab_file,
            {"sp_model_protein": sp_model_protein, "tokenizer_protein": asset_kwargs.pop("tokenizer_protein", None),
             "sp_model_IUPAC": asset_kwargs.pop("sp_model_IUPAC", None),
             "tokenizer_IUPAC": asset_kwargs.pop("tokenizer_IUPAC", None),
             "iupac_file": asset_kwargs.pop("iupac_file", None),
             "protein_file": asset_kwargs.pop("protein_file", None)},
            ("sp_model_protein", "tokenizer_protein", "sp_model_IUPAC", "tokenizer_IUPAC",
             "iupac_file", "protein_file"),
            VOCAB_FILES_NAMES["sp_model_protein"],
            ("protein", "iupac"),
        )
        nucleotide_path = _resolve_domain_assets(
            vocab_file,
            {"sp_model_nucleotide": sp_model_nucleotide,
             "tokenizer_nucleotide": asset_kwargs.pop("tokenizer_nucleotide", None),
             "sp_model_DNA": asset_kwargs.pop("sp_model_DNA", None),
             "sp_model_RNA": asset_kwargs.pop("sp_model_RNA", None),
             "sp_model_FASTA": asset_kwargs.pop("sp_model_FASTA", None),
             "tokenizer_FASTA": asset_kwargs.pop("tokenizer_FASTA", None),
             "nucleotide_file": asset_kwargs.pop("nucleotide_file", None),
             "dna_file": asset_kwargs.pop("dna_file", None),
             "rna_file": asset_kwargs.pop("rna_file", None),
             "fasta_file": asset_kwargs.pop("fasta_file", None)},
            ("sp_model_nucleotide", "tokenizer_nucleotide", "sp_model_DNA", "sp_model_RNA",
             "sp_model_FASTA", "tokenizer_FASTA", "nucleotide_file", "dna_file",
             "rna_file", "fasta_file"),
            VOCAB_FILES_NAMES["sp_model_nucleotide"],
            ("nucleotide", "nucleic", "dna", "rna", "fasta"),
        )

        bos_token = (
            AddedToken(bos_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(bos_token, str)
            else bos_token
        )
        eos_token = (
            AddedToken(eos_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(eos_token, str)
            else eos_token
        )
        unk_token = (
            AddedToken(unk_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(unk_token, str)
            else unk_token
        )
        pad_token = (
            AddedToken(pad_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(pad_token, str)
            else pad_token
        )

        with open(vocab_file, encoding="utf-8") as vocab_handle:
            self.encoder = json.load(vocab_handle)
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.errors = errors
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        bpe_merges = []
        with open(merges_file, encoding="utf-8") as merges_handle:
            for index, line in enumerate(merges_handle):
                line = line.strip()
                if (index == 0 and line.startswith("#version:")) or not line:
                    continue
                bpe_merges.append(tuple(line.split()))
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.cache = {}
        self.pat = pcre.compile(PRETOKENIZE_REGEX)
        if asset_kwargs.get("add_prefix_space", False):
            logger.warning_once(
                f"{self.__class__.__name__} does not support `add_prefix_space`, setting it to True has no effect."
            )

        self.extra_tokenizer_start_mapping = {}
        self.extra_tokenizer_end_mapping = {}
        self._extra_special_tokens = []
        self._domain_offsets = dict(_DOMAIN_OFFSETS)
        self._domain_asset_paths = {
            "tokenizer_SMILES": smiles_path,
            "tokenizer_protein": protein_path,
            "tokenizer_nucleotide": nucleotide_path,
        }
        self._extra_tokenizer_list = [
            {
                "tokenizer_name": "tokenizer_SMILES",
                "tokenizer_path": smiles_path,
                "begin_sp_tokens": ["<SMILES>"],
                "end_sp_tokens": ["</SMILES>"],
                "auto_begin_sp_tokens": [_AUTO_SMILES_BEGIN],
                "auto_end_sp_tokens": [_AUTO_SMILES_END],
            },
            {
                "tokenizer_name": "tokenizer_protein",
                "tokenizer_path": protein_path,
                "begin_sp_tokens": ["<protein>"],
                "end_sp_tokens": ["</protein>"],
                "auto_begin_sp_tokens": [_AUTO_PROTEIN_BEGIN],
                "auto_end_sp_tokens": [_AUTO_PROTEIN_END],
            },
            {
                "tokenizer_name": "tokenizer_nucleotide",
                "tokenizer_path": nucleotide_path,
                "begin_sp_tokens": ["<dna>", "<rna>"],
                "end_sp_tokens": ["</dna>", "</rna>"],
                "auto_begin_sp_tokens": [_AUTO_NUCLEOTIDE_BEGIN],
                "auto_end_sp_tokens": [_AUTO_NUCLEOTIDE_END],
            },
        ]
        self.protect_begin_sp_tokens = ["<MOLFORMULA>"]
        self.protect_end_sp_tokens = ["</MOLFORMULA>"]
        self.auto_begin_sp_tokens = []
        self.auto_end_sp_tokens = []
        self._unk_token = "<unk>"
        self.new_sp_token_offset = [0]
        self.tokenizer_mapping = OrderedDict()
        self._extra_tokenizer_offset_cache: Dict[str, int] = {}

        PreTrainedTokenizer.__init__(
            self,
            vocab_file=vocab_file,
            merges_file=merges_file,
            errors=errors,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            split_special_tokens=split_special_tokens,
            special_tokens_pattern="none",
            **asset_kwargs,
        )

        self.tokenizer_mapping = OrderedDict([("tokenizer_original", self.encoder)])
        for tokenizer_config in self._extra_tokenizer_list:
            self._build_extra_tokenizer(tokenizer_config)
            self._update_special_tokens(tokenizer_config)
            self._update_logical_special_tokens(tokenizer_config)
            self.decoder.update(self._build_extra_decoder(tokenizer_config))

        self._register_fixed_tokens(_DOMAIN_MARKERS, special=True)
        self._register_fixed_tokens(_MULTIMODAL_TOKENS, special=True)

        self.image_token = "<|image_pad|>"
        self.video_token = "<|video_pad|>"
        self.vision_start_token = "<|vision_start|>"
        self.vision_end_token = "<|vision_end|>"
        self.image_token_id = _MULTIMODAL_TOKENS[self.image_token]
        self.video_token_id = _MULTIMODAL_TOKENS[self.video_token]
        self.vision_start_token_id = _MULTIMODAL_TOKENS[self.vision_start_token]
        self.vision_end_token_id = _MULTIMODAL_TOKENS[self.vision_end_token]

        for token in self.protect_begin_sp_tokens:
            self.tokens_trie.add(token)
        for token in self.protect_end_sp_tokens:
            self.tokens_trie.add(token)

        self.check_module_list = [
            SmilesCheckModule(),
            ProteinCheckModule(),
            NucleotideCheckModule(),
        ]

    def _register_fixed_tokens(self, tokens: dict[str, int], *, special: bool) -> None:
        for content, token_id in tokens.items():
            token = AddedToken(
                content,
                lstrip=False,
                rstrip=False,
                single_word=False,
                normalized=False,
                special=special,
            )
            self._added_tokens_encoder[content] = token_id
            self._added_tokens_decoder[token_id] = token
            self.tokens_trie.add(content)

    @property
    def vocab_size(self) -> int:
        return 251392

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self):
        return dict(self.encoder, **self.added_tokens_encoder)

    @property
    def logical_auto_tokens(self):
        return self.auto_begin_sp_tokens + self.auto_end_sp_tokens

    @property
    def extra_tokenizer_bos_keys(self):
        return self.extra_tokenizer_start_mapping.keys()

    @property
    def extra_tokenizer_eos_keys(self):
        return self.extra_tokenizer_end_mapping.keys()

    @property
    def protect_sp_tokens(self):
        return self.protect_begin_sp_tokens + self.protect_end_sp_tokens

    def _build_extra_tokenizer(self, tokenizer_config: dict) -> None:
        sp_model = SentencePieceProcessor()
        sp_model.Load(tokenizer_config["tokenizer_path"])
        self.tokenizer_mapping[tokenizer_config["tokenizer_name"]] = sp_model
        for begin_sp_token, end_sp_token in zip(
            tokenizer_config["begin_sp_tokens"], tokenizer_config["end_sp_tokens"]
        ):
            self.extra_tokenizer_start_mapping[begin_sp_token] = tokenizer_config["tokenizer_name"]
            self.extra_tokenizer_end_mapping[end_sp_token] = tokenizer_config["tokenizer_name"]
        for begin_sp_token, end_sp_token in zip(
            tokenizer_config["auto_begin_sp_tokens"], tokenizer_config["auto_end_sp_tokens"]
        ):
            self.extra_tokenizer_start_mapping[begin_sp_token] = tokenizer_config["tokenizer_name"]
            self.extra_tokenizer_end_mapping[end_sp_token] = tokenizer_config["tokenizer_name"]

    def _build_extra_decoder(self, tokenizer_config: dict) -> Dict[int, str]:
        sp_model = self.tokenizer_mapping[tokenizer_config["tokenizer_name"]]
        offset = self._domain_offsets[tokenizer_config["tokenizer_name"]]
        limit = min(sp_model.get_piece_size(), 1024)
        return {offset + index: sp_model.id_to_piece(index) for index in range(limit)}

    def _update_logical_special_tokens(self, tokenizer_config: dict) -> None:
        for begin_sp_token, end_sp_token in zip(
            tokenizer_config["auto_begin_sp_tokens"], tokenizer_config["auto_end_sp_tokens"]
        ):
            self.auto_begin_sp_tokens.append(begin_sp_token)
            self.auto_end_sp_tokens.append(end_sp_token)
            self.tokens_trie.add(begin_sp_token)
            self.tokens_trie.add(end_sp_token)

    def _update_special_tokens(self, tokenizer_config: dict) -> None:
        # Fixed release IDs are registered once after all sub-tokenizers are built.
        return None

    def _extra_tokenizer_offset(self, tokenizer_key) -> int:
        return self._domain_offsets[tokenizer_key]

    def _pop_logical_sp_token(self, extra_tokenizer_stack: list, mapping_name: str) -> None:
        end_mapping = extra_tokenizer_stack.pop()
        if end_mapping != self.extra_tokenizer_end_mapping[mapping_name]:
            logger.warning_once(
                f"Encounter incorrect nesting of extra tokenizer: {self.extra_tokenizer_end_mapping[mapping_name]} and {end_mapping}"
            )
            logger.warning_once("This may lead to unexpected behaviour of the tokenizer, please check your input.")

    def _auto_detect(self, text: str) -> list[str]:
        """Apply automatic detectors in priority order without reclassifying matches."""
        segments = [text]
        for check_module in self.check_module_list:
            detected = []
            locked = False
            for segment in segments:
                if segment in self.auto_begin_sp_tokens:
                    detected.append(segment)
                    locked = True
                elif segment in self.auto_end_sp_tokens:
                    detected.append(segment)
                    locked = False
                elif locked:
                    detected.append(segment)
                else:
                    detected.extend(check_module.re_split(segment))
            segments = detected
        return segments

    def tokenize(self, text: TextInput, **kwargs) -> List[str]:
        split_special_tokens = kwargs.pop("split_special_tokens", self.split_special_tokens)
        text, kwargs = self.prepare_for_tokenization(text, **kwargs)
        if split_special_tokens:
            no_split_token = []
            tokens = [text]
        else:
            no_split_token = self._added_tokens_encoder.keys()
            tokens = self.tokens_trie.split(text)

        for index, token in enumerate(tokens):
            if token in no_split_token:
                tok_extended = self._added_tokens_decoder.get(self._added_tokens_encoder[token], None)
                left = tokens[index - 1] if index > 0 else None
                right = tokens[index + 1] if index < len(tokens) - 1 else None
                if isinstance(tok_extended, AddedToken):
                    if tok_extended.rstrip and right:
                        tokens[index + 1] = right.lstrip()
                    if tok_extended.lstrip and left:
                        tokens[index - 1] = left.rstrip()
                    if tok_extended.single_word and left and left[-1] != " ":
                        tokens[index - 1] += token
                        tokens[index] = ""
                    elif tok_extended.single_word and right and right[0] != " ":
                        tokens[index + 1] = token + tokens[index + 1]
                        tokens[index] = ""
                else:
                    raise ValueError(
                        f"{tok_extended} cannot be tokenized because it was not properly added"
                        f" to the tokenizer. This means that it is not an `AddedToken` but a {type(tok_extended)}"
                    )

        tokenized_text = []
        new_tokens = []
        not_split_flag = 0
        for token in tokens:
            if not token:
                continue
            if token in no_split_token or token in self.protect_sp_tokens:
                new_tokens.append(token)
                if token in self.extra_tokenizer_bos_keys or token in self.protect_begin_sp_tokens:
                    not_split_flag += 1
                elif token in self.extra_tokenizer_eos_keys or token in self.protect_end_sp_tokens:
                    not_split_flag = max(0, not_split_flag - 1)
            else:
                if not_split_flag:
                    new_tokens.append(token)
                else:
                    new_tokens.extend(self._auto_detect(token))
        tokens = new_tokens

        extra_tokenizer_stack = []
        for token in tokens:
            if not token:
                continue
            if token in self.protect_sp_tokens:
                tokenized_text.extend(self._tokenize(token))
            elif token in no_split_token:
                tokenized_text.append(token)
                if token in self.extra_tokenizer_bos_keys:
                    extra_tokenizer_stack.append(self.extra_tokenizer_start_mapping[token])
                elif token in self.extra_tokenizer_eos_keys:
                    if extra_tokenizer_stack:
                        self._pop_logical_sp_token(extra_tokenizer_stack, token)
            elif token in self.auto_begin_sp_tokens:
                tokenized_text.append(token)
                extra_tokenizer_stack.append(self.extra_tokenizer_start_mapping[token])
            elif token in self.auto_end_sp_tokens:
                tokenized_text.append(token)
                if extra_tokenizer_stack:
                    self._pop_logical_sp_token(extra_tokenizer_stack, token)
            else:
                tokenized_text.extend(self._tokenize(token, extra_tokenizer_stack=extra_tokenizer_stack))
        return tokenized_text

    def prepare_for_tokenization(self, text, is_split_into_words=False, **kwargs):
        if isinstance(text, str):
            text = unicodedata.normalize("NFC", text)
        elif isinstance(text, (list, tuple)):
            text = [unicodedata.normalize("NFC", item) for item in text]
        return text, kwargs

    def _tokenize(self, text, **kwargs):
        extra_tokenizer_stack = kwargs.pop("extra_tokenizer_stack", False)
        if extra_tokenizer_stack:
            sp_model = self.tokenizer_mapping[extra_tokenizer_stack[-1]]
            tokenized_text = sp_model.encode(text, out_type=str)
            tokenized_id = sp_model.encode(text, out_type=int)
            final_tokenized_text = []
            for text_piece, id_piece in zip(tokenized_text, tokenized_id):
                if id_piece == 0:
                    final_tokenized_text.extend(self._bpe_tokenize(text_piece))
                else:
                    final_tokenized_text.append(text_piece)
            return final_tokenized_text
        return self._bpe_tokenize(text)

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        pairs = get_pairs(word)
        if not pairs:
            return token
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            index = 0
            while index < len(word):
                try:
                    next_index = word.index(first, index)
                except ValueError:
                    new_word.extend(word[index:])
                    break
                else:
                    new_word.extend(word[index:next_index])
                    index = next_index
                if word[index] == first and index < len(word) - 1 and word[index + 1] == second:
                    new_word.append(first + second)
                    index += 2
                else:
                    new_word.append(word[index])
                    index += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)
        result = " ".join(word)
        self.cache[token] = result
        return result

    def _bpe_tokenize(self, text, **kwargs):
        text = text.replace("▁", " ")
        bpe_tokens = []
        for token in pcre.findall(self.pat, text):
            token = "".join(self.byte_encoder[byte] for byte in token.encode("utf-8"))
            bpe_tokens.extend(bpe_token for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def convert_tokens_to_ids(self, tokens: Union[str, List[str]]) -> Union[int, List[int]]:
        if tokens is None:
            return None
        if isinstance(tokens, str):
            return self._convert_token_to_id_with_added_voc(tokens)
        ids = []
        extra_tokenizer_stack = []
        for token in tokens:
            if token not in self.logical_auto_tokens:
                ids.append(
                    self._convert_token_to_id_with_added_voc(token, extra_tokenizer_stack=extra_tokenizer_stack)
                )
            if token in self.extra_tokenizer_bos_keys:
                extra_tokenizer_stack.append(self.extra_tokenizer_start_mapping[token])
            elif token in self.extra_tokenizer_eos_keys:
                if extra_tokenizer_stack:
                    self._pop_logical_sp_token(extra_tokenizer_stack, token)
        return ids

    def _convert_token_to_id_with_added_voc(self, token, **kwargs):
        if token is None:
            return None
        if token in self._added_tokens_encoder:
            return self._added_tokens_encoder[token]
        return self._convert_token_to_id(token, **kwargs)

    def _convert_token_to_id(self, token, **kwargs):
        extra_tokenizer_stack = kwargs.pop("extra_tokenizer_stack", False)
        if extra_tokenizer_stack:
            sp_model = self.tokenizer_mapping[extra_tokenizer_stack[-1]]
            token_id = sp_model.piece_to_id(token)
            if token_id == sp_model.unk_id():
                return self.encoder.get(token, self.encoder.get(self._unk_token))
            return token_id + self._extra_tokenizer_offset(extra_tokenizer_stack[-1])
        return self.encoder.get(token, self.encoder.get(self._unk_token))

    def _convert_id_to_token(self, index):
        return self.decoder.get(index, "")

    def convert_tokens_to_string(self, tokens):
        text = "".join(tokens)
        text = text.replace("▁", "Ġ").replace("\n", "Ċ")
        return bytearray([self.byte_decoder[char] for char in text]).decode("utf-8", errors=self.errors)

    def decode(
        self,
        token_ids,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: Optional[bool] = False,
        spaces_between_special_tokens: bool = False,
        **kwargs,
    ) -> str:
        return super().decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            spaces_between_special_tokens=spaces_between_special_tokens,
            **kwargs,
        )

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> Tuple[str]:
        if not os.path.isdir(save_directory):
            logger.error(f"Vocabulary path ({save_directory}) should be a directory")
            return
        prefix = f"{filename_prefix}-" if filename_prefix else ""
        vocab_path = os.path.join(save_directory, prefix + VOCAB_FILES_NAMES["vocab_file"])
        merges_path = os.path.join(save_directory, prefix + VOCAB_FILES_NAMES["merges_file"])
        smiles_path = os.path.join(save_directory, prefix + VOCAB_FILES_NAMES["sp_model_SMILES"])
        protein_path = os.path.join(save_directory, prefix + VOCAB_FILES_NAMES["sp_model_protein"])
        nucleotide_path = os.path.join(save_directory, prefix + VOCAB_FILES_NAMES[
            "sp_model_nucleotide"
        ])
        with open(vocab_path, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(self.encoder, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        with open(merges_path, "w", encoding="utf-8") as writer:
            writer.write("#version: 0.2\n")
            index = 0
            for bpe_tokens, token_index in sorted(self.bpe_ranks.items(), key=lambda item: item[1]):
                if index != token_index:
                    logger.warning(
                        f"Saving vocabulary to {merges_path}: BPE merge indices are not consecutive."
                        " Please check that the tokenizer is not corrupted!"
                    )
                    index = token_index
                writer.write(" ".join(bpe_tokens) + "\n")
                index += 1
        for path, name in (
            (smiles_path, "tokenizer_SMILES"),
            (protein_path, "tokenizer_protein"),
            (nucleotide_path, "tokenizer_nucleotide"),
        ):
            with open(path, "wb") as stream:
                stream.write(self.tokenizer_mapping[name].serialized_model_proto())
        return vocab_path, merges_path


InternS2MobiusTokenizer = InternS1Tokenizer


__all__ = ["InternS1Tokenizer", "InternS2MobiusTokenizer"]
