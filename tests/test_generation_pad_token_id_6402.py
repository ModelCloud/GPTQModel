# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""#6402: loading a checkpoint must not rewrite its generation pad policy.

#6386 copied the tokenizer's ``pad_token_id`` onto the loaded model's
``generation_config`` unconditionally. That silently discarded a
``generation_config.json`` that pins a pad id, and turned an explicit ``null``
(no pad token) into the tokenizer's id, which changes ``generate()`` output.

The pad backfill only ever existed to repair a config an *empty* tokenizer had
already corrupted (#6361). #6386 rejects those tokenizers, and the repair now
happens on ``config.pad_token_id`` inside ``load_explicit_tokenizer`` before
the model is built, so the load path must leave ``generation_config`` alone.
"""

from __future__ import annotations

import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from gptqmodel import DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
from gptqmodel.utils.backend import BACKEND
from tests.tiny_tokenizer import write_tiny_tokenizer


VOCAB = 32


def _write_checkpoint(path, *, generation_pad_token_id) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=2,
        eos_token_id=3,
        # The model config keeps the historical 0; the *generation* policy is
        # what this test is about.
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = Qwen3ForCausalLM(config).eval()
    model.save_pretrained(path, safe_serialization=True)
    write_tiny_tokenizer(path, vocab_size=VOCAB)
    (path / "generation_config.json").write_text(
        json.dumps({"do_sample": False, "temperature": 0.5,
                    "pad_token_id": generation_pad_token_id})
    )


def _load(path):
    return GPTQModel.load(
        str(path),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
        backend=BACKEND.TORCH,
        attn=EagerAttn(),
    )


def test_tokenizer_pad_id_differs_from_the_pinned_checkpoint_id(tmp_path):
    """Precondition for both cases: the tokenizer's pad id is 0."""

    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=1)
    loaded = _load(path)
    assert loaded.tokenizer.pad_token_id == 0
    assert (path / "generation_config.json").is_file()


@pytest.mark.parametrize(
    "pinned_pad_token_id",
    [None, 1],
    ids=["checkpoint-unset", "checkpoint-pinned"],
)
def test_load_preserves_the_checkpoint_generation_pad(tmp_path, pinned_pad_token_id):
    path = tmp_path / "source"
    _write_checkpoint(path, generation_pad_token_id=pinned_pad_token_id)

    loaded = _load(path)

    # The tokenizer really does disagree with the checkpoint policy, so a
    # regression cannot pass by accident.
    assert loaded.tokenizer.pad_token_id == 0
    assert loaded.model.generation_config.pad_token_id == pinned_pad_token_id
