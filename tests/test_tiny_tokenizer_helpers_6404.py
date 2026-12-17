# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The tiny tokenizer helpers must survive the #6386 checkpoint load path.

``load_hf_tokenizer`` rejects a checkpoint tokenizer that cannot encode
ordinary text (#6361/#6386), and it inspects the tokenizer ``Tokenicer``
rebuilds from the saved files rather than the in-memory object. A fixture that
looks usable in memory can therefore fail the moment it is written to disk.
Every helper must round-trip through ``load_hf_tokenizer``.
"""

import pytest

from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.utils.hf import load_hf_tokenizer, tokenizer_is_usable
from tests.tiny_remote_models import build_wordlevel_tokenizer
from tests.tiny_tokenizer import write_tiny_tokenizer


PROSE = "The quick brown fox jumps over the lazy dog"


def _load_back(tmp_path, vocab_size):
    """Run the real checkpoint load path: config on disk plus the guard."""

    config = Qwen2Config(vocab_size=vocab_size, hidden_size=64, intermediate_size=128)
    config.save_pretrained(tmp_path)
    return config, load_hf_tokenizer(str(tmp_path), model_config=config)


@pytest.mark.parametrize("vocab_size", [128, 64, 32])
def test_write_tiny_tokenizer_round_trips(vocab_size, tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=vocab_size)
    config, loaded = _load_back(tmp_path, vocab_size)

    assert len(loaded) <= vocab_size
    assert tokenizer_is_usable(loaded, config)
    assert max(loaded(PROSE)["input_ids"]) < vocab_size


@pytest.mark.parametrize("vocab_size", [128, 64, 32, 16])
def test_build_wordlevel_tokenizer_round_trips(vocab_size, tmp_path):
    build_wordlevel_tokenizer(vocab_size).save_pretrained(tmp_path)
    config, loaded = _load_back(tmp_path, vocab_size)

    assert len(loaded) <= vocab_size
    assert tokenizer_is_usable(loaded, config), (
        "a reloaded fixture tokenizer must encode ordinary text (#6404)"
    )
    assert max(loaded(PROSE)["input_ids"]) < vocab_size
    # The fixture contract other tests rely on.
    assert (
        loaded.pad_token,
        loaded.bos_token,
        loaded.eos_token,
        loaded.unk_token,
    ) == ("<pad>", "<s>", "</s>", "<unk>")
