# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pcre
from transformers.tokenization_python import PythonBackend

from gptqmodel._tokenicer_import import Encoding

from ..qwen.tokenization_qwen import PAT_STR, SPECIAL_TOKENS, QWenTokenizer, _read_bpe


class Emu3Tokenizer(QWenTokenizer):
    """BAAI extends the Qwen text vocabulary with a separately serialized visual alphabet."""
    vocab_files_names = {"vocab_file": "emu3.tiktoken", "vision_file": "emu3_vision_tokens.txt"}

    def __init__(self, vocab_file, vision_file, errors="replace", **kwargs):
        self.errors = errors
        self.mergeable_ranks = _read_bpe(vocab_file)
        self.visual_tokens = Path(vision_file).read_text(encoding="utf-8").splitlines()
        self.special_tokens = dict(SPECIAL_TOKENS)
        offset = max(self.special_tokens.values()) + 1
        self.special_tokens.update((token, offset + i) for i, token in enumerate(self.visual_tokens))
        self.tokenizer = Encoding("Emu3", pat_str=PAT_STR, mergeable_ranks=self.mergeable_ranks,
                                  special_tokens=SPECIAL_TOKENS)
        self.decoder = {rank: token for token, rank in self.mergeable_ranks.items()}
        self.decoder.update({rank: token for token, rank in self.special_tokens.items()})
        self.eod_id = self.special_tokens["<|endoftext|>"]
        PythonBackend.__init__(self, errors=errors, **kwargs)

    @property
    def vocab_size(self):
        return len(self.decoder)

    def tokenize(self, text, allowed_special="all", disallowed_special=(), **kwargs):
        # The visual alphabet is a fixed-width decimal range. Enumerating its 32k
        # symbols as regex alternatives exceeds PCRE2's compiled pattern limit.
        out = []
        start = 0
        for match in pcre.finditer(r"<\|(?:visual token [0-9]{6}|image (?:token|start|end))\|>", text):
            token = match.group()
            if token not in self.special_tokens:
                continue
            if allowed_special != "all" and token not in allowed_special:
                if disallowed_special == "all" or token in disallowed_special:
                    raise ValueError(f"Disallowed visual token {token!r}")
                continue
            out.extend(super().tokenize(text[start:match.start()], allowed_special, disallowed_special, **kwargs))
            out.append(token)
            start = match.end()
        out.extend(super().tokenize(text[start:], allowed_special, disallowed_special, **kwargs))
        return out

    def _decode(self, token_ids, skip_special_tokens=False, errors=None, **kwargs):
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        tokens = (self.decoder[index] for index in ids if not skip_special_tokens or index < self.eod_id)
        return b"".join(t if isinstance(t, bytes) else t.encode() for t in tokens).decode(errors=errors or self.errors)

    def save_vocabulary(self, save_directory, filename_prefix=None, **kwargs):
        import base64

        prefix = f"{filename_prefix}-" if filename_prefix else ""
        text, vision = (Path(save_directory) / (prefix + name) for name in self.vocab_files_names.values())
        with text.open("wb") as stream:
            for token, index in self.mergeable_ranks.items():
                stream.write(base64.b64encode(token) + b" " + str(index).encode() + b"\n")
        vision.write_text("\n".join(self.visual_tokens) + "\n", encoding="utf-8")
        return str(text), str(vision)
