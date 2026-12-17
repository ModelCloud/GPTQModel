# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2023 The HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Nougat tokenizer backed by the package-owned tokenizers backend."""

import importlib.util
from functools import partial
from multiprocessing import Pool

import numpy as np
import pcre
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE

from ._framework import TokenizersBackend


VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "merges_file": "merges.txt",
    "tokenizer_file": "tokenizer.json",
}


def _is_levenshtein_available() -> bool:
    try:
        return importlib.util.find_spec("Levenshtein") is not None
    except (ImportError, ValueError):
        return False


def _is_nltk_available() -> bool:
    try:
        return importlib.util.find_spec("nltk") is not None
    except (ImportError, ValueError):
        return False


if _is_levenshtein_available():
    from Levenshtein import ratio

if _is_nltk_available():
    import nltk


def _require_postprocess_backends() -> None:
    missing = []
    if not _is_nltk_available():
        missing.append("nltk")
    if not _is_levenshtein_available():
        missing.append("levenshtein")
    if missing:
        raise ImportError(
            f"NougatTokenizer.post_process_generation requires the {', '.join(missing)} package(s)."
        )


def markdown_compatible(text: str) -> str:
    """Make text compatible with Markdown formatting."""
    text = pcre.sub(
        r"^\(([\d.]+[a-zA-Z]?)\) \\\[(.+?)\\\]$",
        r"\[\2 \\tag{\1}\]",
        text,
        flags=pcre.MULTILINE,
    )
    text = pcre.sub(
        r"^\\\[(.+?)\\\] \(([\d.]+[a-zA-Z]?)\)$",
        r"\[\1 \\tag{\2}\]",
        text,
        flags=pcre.MULTILINE,
    )
    text = pcre.sub(
        r"^\\\[(.+?)\\\] \(([\d.]+[a-zA-Z]?)\) (\\\[.+?\\\])$",
        r"\[\1 \\tag{\2}\] \3",
        text,
        flags=pcre.MULTILINE,
    )
    text = text.replace(r"\. ", ". ")
    text = text.replace(r"\bm{", r"\mathbf{").replace(r"{\\bm ", r"\mathbf{")
    text = pcre.sub(r"\\mbox{ ?\\boldmath\$(.*?)\$}", r"\\mathbf{\1}", text)
    text = pcre.sub(
        r"((?:http|ftp|https):\/\/(?:[\w_-]+(?:(?:\.[\w_-]+)+))(?:[\w.,@?^=%&:\/~+#-]*[\w@?^=%&\/~+#-]))",
        r"[\1](\1)",
        text,
    )
    text = pcre.sub(r"```\s*(.+?)\s*```", r"```\n\1\n```", text, flags=pcre.DOTALL)
    return text


def normalize_list_like_lines(generation):
    """Normalize lines that resemble list items."""
    lines = generation.split("\n")
    output_lines = []
    for line_no, line in enumerate(lines):
        match = pcre.search(r". ([-*]) ", line)
        if not match or line[0] not in ("-", "*"):
            output_lines.append(line)
            continue
        delim = match.group(1) + " "
        splits = line.split(delim)[1:]
        replacement = ""
        delim1 = line[0] + " "

        for i, item in enumerate(splits):
            level = 0
            potential_numeral, _, rest = item.strip().partition(" ")
            if not rest:
                continue
            if pcre.match(
                r"^[\dixv]+((?:\.[\dixv])?)+$",
                potential_numeral,
                flags=pcre.IGNORECASE | pcre.MULTILINE,
            ):
                level = potential_numeral.count(".")

            replacement += (
                ("\n" if i > 0 else "")
                + ("\t" * level)
                + (delim if i > 0 or line_no == 0 else delim1)
                + item.strip()
            )

        if line_no == len(lines) - 1:
            replacement += "\n"

        output_lines.append(replacement)

    return "\n".join(output_lines)


def find_next_punctuation(text: str, start_idx=0):
    """Find the index of the next punctuation mark."""
    for i in range(start_idx, len(text)):
        if text[i] in [".", "?", "!", "\n"]:
            return i
    return None


def truncate_repetitions(text: str, min_len: int = 30) -> str:
    """Truncate repeating segments at the end of the input string."""
    text_lower = text.lower()
    text_length = len(text_lower)

    if text_length < 2 * min_len:
        return text

    max_repetition_length = None
    for repetition_length in range(min_len, int(text_length / 2)):
        same = True
        for i in range(0, repetition_length):
            if (
                text_lower[text_length - repetition_length - i - 1]
                != text_lower[text_length - i - 1]
            ):
                same = False
                break

        if same:
            max_repetition_length = repetition_length

    if max_repetition_length is None:
        return text

    lcs = text_lower[-max_repetition_length:]

    substituted_text = text
    substituted_text_lower = text_lower
    while substituted_text_lower.endswith(lcs):
        substituted_text = substituted_text[:-max_repetition_length]
        substituted_text_lower = substituted_text_lower[:-max_repetition_length]

    repeating_tail = text_lower[len(substituted_text_lower) :]

    substituted_text_lower_out = substituted_text_lower
    while True:
        sentence_end = find_next_punctuation(
            text_lower, len(substituted_text_lower_out)
        )
        sentence_start = find_next_punctuation(
            text_lower[::-1], len(substituted_text_lower_out)
        )
        if sentence_end and sentence_start:
            sentence = text_lower[sentence_start:sentence_end]
            substituted_text_lower_out = text_lower[: sentence_end + 1]
            if sentence in repeating_tail:
                break
        else:
            break

    text_out = text[: len(substituted_text_lower_out)]
    return text_out


def remove_numbers(lines):
    def _clean(s):
        return pcre.sub(r"(?:[\d_]|\*\*)", "", s).strip()

    if isinstance(lines, str):
        return _clean(lines)
    out = []
    for line in lines:
        out.append(_clean(line))
    return out


def get_slices(lines, clean_lines):
    """Get slices of text based on the Nougat post-processing heuristics."""
    indices = np.zeros(len(lines))
    for i in range(len(lines) - 1):
        j = i + 1
        while not clean_lines[j] and j < len(lines) - 1:
            j += 1
        if (
            len(clean_lines[i]) < 200
            and len(clean_lines[i]) > 3
            and len(clean_lines[j]) < 200
            and len(clean_lines[j]) > 3
            and not clean_lines[i].startswith("[MISSING_PAGE")
            and (
                clean_lines[i] == clean_lines[j]
                or ratio(clean_lines[i], clean_lines[j]) > 0.9
            )
        ):
            indices[i:j] = 1
    ids = np.where(indices)[0]
    slices = []
    if len(ids) == 0:
        return slices
    j0 = 0
    for j, x in enumerate(np.diff(ids) > 3):
        if x:
            slices.append((ids[j0], ids[j] + 2))
            j0 = j + 1
    slices.append((ids[j0], ids[-1] + 2))
    return [sli for sli in slices if sli[1] - sli[0] > 15]


def remove_slice_from_lines(lines, clean_text, slice) -> str:
    """Remove a slice of text from the lines based on Nougat's heuristics."""
    base = clean_text[slice[0]]
    section = list(slice)
    check_start_flag = False
    for line_idx in range(max(0, slice[0] - 1), max(0, slice[0] - 5), -1):
        if not lines[line_idx]:
            continue
        if lines[line_idx] == "## References":
            section[0] = line_idx
            break
        elif ratio(base, remove_numbers(lines[line_idx])) < 0.9:
            section[0] = line_idx + 1
            potential_ref = remove_numbers(
                lines[max(0, line_idx - 1)].partition("* [")[-1]
            )
            if (
                len(potential_ref) >= 0.75 * len(base)
                and ratio(base, potential_ref) < 0.9
            ):
                section[0] = line_idx
            check_start_flag = True
            break
    for line_idx in range(min(len(lines), slice[1]), min(len(lines), slice[1] + 5)):
        if ratio(base, remove_numbers(lines[line_idx])) < 0.9:
            section[1] = line_idx
            break
    if len(lines) <= section[1]:
        section[1] = len(lines) - 1
    to_delete = "\n".join(lines[section[0] : section[1] + 1])
    itera, iterb = enumerate(lines[section[1] - 1]), enumerate(lines[section[1]])
    while True:
        try:
            (ia, a) = next(itera)
            while a.isnumeric():
                (ia, a) = next(itera)
            (ib, b) = next(iterb)
            while b.isnumeric():
                (ib, b) = next(iterb)
            if a != b:
                break
        except StopIteration:
            break
    if check_start_flag and "* [" in to_delete:
        to_delete = "* [" + to_delete.partition("* [")[-1]
    try:
        delta = len(lines[section[1]]) - ib - 1
        if delta > 0:
            to_delete = to_delete[:-delta]
    except UnboundLocalError:
        pass

    return to_delete.strip()


class NougatTokenizer(TokenizersBackend):
    """Tokenizer for Nougat with markdown post-processing helpers."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]
    model = BPE

    def __init__(
        self,
        errors: str = "replace",
        unk_token: str = "<unk>",
        bos_token: str = "<s>",
        eos_token: str = "</s>",
        pad_token: str = "<pad>",
        vocab: str | dict | list | None = None,
        merges: str | list | None = None,
        **kwargs,
    ):
        self._vocab = (
            vocab
            if vocab is not None
            else {
                str(bos_token): 0,
                str(pad_token): 1,
                str(eos_token): 2,
                str(unk_token): 3,
                "[START_REF]": 4,
            }
        )
        self._merges = merges or []
        self._tokenizer = Tokenizer(
            BPE(
                vocab=self._vocab,
                merges=self._merges,
                dropout=None,
                continuing_subword_prefix="",
                end_of_word_suffix="",
                fuse_unk=False,
            )
        )

        self._tokenizer.normalizer = normalizers.NFKC()
        self._tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    pattern="SPL1T-TH1S-Pl3A5E", behavior="removed", invert=False
                ),
                pre_tokenizers.Digits(individual_digits=True),
                pre_tokenizers.Split(
                    pattern=r"[\(\)\[\]\{\}]|([!\"#\$%\&'\*\+,\-\./:;<=>\?\\\^_`\|\~])\1*",
                    behavior="isolated",
                    invert=False,
                ),
                pre_tokenizers.Split(pattern="\n", behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(
                    add_prefix_space=False, trim_offsets=True, use_regex=True
                ),
            ]
        )
        self._tokenizer.decoder = decoders.ByteLevel(
            add_prefix_space=True, trim_offsets=True, use_regex=True
        )

        super().__init__(
            errors=errors,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            **kwargs,
        )
        self._tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{bos_token}:0 $A:0 {eos_token}:0",
            pair="$A:0 $B:1",
            special_tokens=[
                (str(eos_token), self.eos_token_id),
                (str(bos_token), self.bos_token_id),
            ],
        )

        self._tokenizer.enable_truncation(max_length=4096)
        self._tokenizer.enable_padding(
            length=4096, pad_id=self.pad_token_id, pad_token=str(pad_token)
        )

    def remove_hallucinated_references(self, text: str) -> str:
        """Remove hallucinated or missing references from the text."""
        lines = text.split("\n")
        if len(lines) == 0:
            return ""
        clean_lines = remove_numbers(lines)
        slices = get_slices(lines, clean_lines)
        to_delete = []
        for slice in slices:
            to_delete.append(remove_slice_from_lines(lines, clean_lines, slice))
        for to_delete in reversed(to_delete):
            text = text.replace(to_delete, "\n\n[MISSING_PAGE_POST]\n\n")
        text = pcre.sub(
            r"## References\n+\[MISSING_PAGE_POST(:\d+)?\]",
            "\n\n[MISSING_PAGE_POST\\1]",
            text,
        )
        return text

    def correct_tables(self, generation: str) -> str:
        """Fix tables/tabulars to match the markdown format needed."""
        for line in generation.split("\n"):
            if (
                line.count("\\begin{tabular}") > 15
                or line.count("\\multicolumn") > 60
                or line.count("&") > 400
            ):
                generation = generation.replace(line, "")

        generation = generation.replace(
            "\\begin{table} \\begin{tabular}", "\\begin{table}\n\\begin{tabular}"
        )
        generation = generation.replace(
            "\\end{tabular} \\end{table}", "\\end{tabular}\n\\end{table}"
        )
        generation = generation.replace("\\end{table} Tab", "\\end{table}\nTab")

        generation = pcre.sub(
            r"(^.+)\\begin{tab",
            r"\1\n\\begin{tab",
            generation,
            flags=pcre.MULTILINE,
        )

        generation = generation.replace(
            r"\begin{tabular}{l l}  & \\ \end{tabular}", ""
        )
        generation = generation.replace(
            "\\begin{tabular}{}\n\n\\end{tabular}", ""
        )
        return generation

    def post_process_single(self, generation: str, fix_markdown: bool = True) -> str:
        """Postprocess a single generated text."""
        generation = pcre.sub(
            r"(?:\n|^)#+ \d*\W? ?(.{100,})", r"\n\1", generation
        )
        generation = generation.strip()
        generation = generation.replace("\n* [leftmargin=*]\n", "\n")
        generation = pcre.sub(
            r"^#+ (?:[\d+\.]+|[ixv\.]+)?\s*(?:$|\n\s*)",
            "",
            generation,
            flags=pcre.MULTILINE,
        )
        lines = generation.split("\n")
        if (
            lines[-1].startswith("#")
            and lines[-1].lstrip("#").startswith(" ")
            and len(lines) > 1
        ):
            generation = "\n".join(lines[:-1])
        generation = truncate_repetitions(generation)
        generation = self.remove_hallucinated_references(generation)
        generation = pcre.sub(
            r"^\* \[\d+\](\s?[A-W]\.+\s?){10,}.*$",
            "",
            generation,
            flags=pcre.MULTILINE,
        )
        generation = pcre.sub(
            r"^(\* \[\d+\])\[\](.*)$",
            r"\1\2",
            generation,
            flags=pcre.MULTILINE,
        )
        generation = pcre.sub(r"(^\w\n\n|\n\n\w$)", "", generation)
        generation = pcre.sub(
            r"([\s.,()])_([a-zA-Z0-9])__([a-zA-Z0-9]){1,3}_([\s.,:()])",
            r"\1\(\2_{\3}\)\4",
            generation,
        )
        generation = pcre.sub(
            r"([\s.,\d])_([a-zA-Z0-9])_([\s.,\d;])",
            r"\1\(\2\)\3",
            generation,
        )
        generation = pcre.sub(
            r"(\nFootnote .*?:) (?:footnotetext|thanks):\W*(.*(?:\n\n|$))",
            r"\1 \2",
            generation,
        )
        generation = pcre.sub(r"\[FOOTNOTE:.+?\](.*?)\[ENDFOOTNOTE\]", "", generation)
        generation = normalize_list_like_lines(generation)

        if generation.endswith((".", "}")):
            generation += "\n\n"
        if pcre.match(r"[A-Z0-9,;:]$", generation):
            generation += " "
        elif generation.startswith(("#", "**", "\\begin")):
            generation = "\n\n" + generation
        elif generation.split("\n")[-1].startswith(("#", "Figure", "Table")):
            generation = generation + "\n\n"
        else:
            try:
                last_word = generation.split(" ")[-1]
                if last_word in nltk.corpus.words.words():
                    generation += " "
            except LookupError:
                generation += " "

        generation = self.correct_tables(generation)
        generation = generation.replace("\\begin{array}[]{", "\\begin{array}{")
        generation = pcre.sub(
            r"\\begin{tabular}{([clr ]){2,}}\s*[& ]*\s*(\\\\)? \\end{tabular}",
            "",
            generation,
        )
        generation = pcre.sub(r"(\*\*S\. A\. B\.\*\*\n+){2,}", "", generation)
        generation = pcre.sub(r"^#+( [\[\d\w])?$", "", generation, flags=pcre.MULTILINE)
        generation = pcre.sub(r"^\.\s*$", "", generation, flags=pcre.MULTILINE)
        generation = pcre.sub(r"\n{3,}", "\n\n", generation)
        if fix_markdown:
            return markdown_compatible(generation)
        return generation

    def post_process_generation(
        self,
        generation: str | list[str],
        fix_markdown: bool = True,
        num_workers: int | None = None,
    ) -> str | list[str]:
        """Postprocess a generated text or a list of generated texts."""
        _require_postprocess_backends()

        if isinstance(generation, list):
            if num_workers is not None and isinstance(num_workers, int):
                with Pool(num_workers) as p:
                    return p.map(
                        partial(
                            self.post_process_single, fix_markdown=fix_markdown
                        ),
                        generation,
                    )
            return [
                self.post_process_single(s, fix_markdown=fix_markdown)
                for s in generation
            ]
        return self.post_process_single(generation, fix_markdown=fix_markdown)


__all__ = ["NougatTokenizer"]
