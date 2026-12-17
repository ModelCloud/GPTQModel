# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small byte-level tokenizers for CPU fixtures.

Transformers 5 builds a one-token tokenizer for a checkpoint directory without
tokenizer files, and GPT-QModel rejects that tokenizer (#6361). Tests that only
need a loadable model must therefore ship a tokenizer, and it has to survive the
loader's class selection: a ``WordLevel`` model is rebuilt as a ``BPE`` without
an unknown token and then cannot encode arbitrary text. A byte-level BPE keeps
encoding text, and its vocabulary is capped at ``vocab_size`` so every id fits
the tiny embedding these fixtures build.
"""

from __future__ import annotations

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from gptqmodel.models.ports.runtime import TokenizersBackend


# Lowercase frequency order keeps the probe text encodable even when the
# embedding only has room for a handful of characters (vocab_size=16).
_LETTERS = "etaoinshrdlucmfwypvbgkjqxz"


def write_tiny_tokenizer(path, *, vocab_size: int = 128, texts=None) -> None:
    """Write a byte-level BPE tokenizer with at most ``vocab_size`` tokens."""

    special_tokens = ["<pad>", "<unk>", "<eos>"]
    alphabet_size = max(1, vocab_size - len(special_tokens))
    alphabet = list((_LETTERS + _LETTERS.upper() + "0123456789.,!? ")[:alphabet_size])
    if texts is None:
        # Train only on characters that are in the initial alphabet: the
        # trainer adds every unseen corpus character as a token, which would
        # push the vocabulary past ``vocab_size`` and the ids past the tiny
        # embedding.
        texts = ("".join(alphabet) * 2,)

    backend = Tokenizer(models.BPE(unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        list(texts),
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            initial_alphabet=alphabet,
        ),
    )
    TokenizersBackend(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
    ).save_pretrained(path)
