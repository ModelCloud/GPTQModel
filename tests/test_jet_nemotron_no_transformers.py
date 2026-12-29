# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Jet-Nemotron local port loads and runs without Transformers installed."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]

_BODY = textwrap.dedent(
    """
    import importlib.abc
    import sys
    from pathlib import Path

    class BlockTransformers(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "transformers" or fullname.startswith("transformers."):
                raise ImportError(f"blocked {fullname}")
            return None

    sys.meta_path.insert(0, BlockTransformers())

    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from gptqmodel.models.ports.jet_nemotron import (
        JetNemotronConfig,
        JetNemotronForCausalLM,
    )

    checkpoint = Path(sys.argv[1]) / "jet"
    config = JetNemotronConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["jet", "attn", "swa"],
        efficient_attention_config={
            "jet": {
                "mode": "chunk",
                "conv_size": 4,
                "dconv_generator_reduction": 4,
                "dconv_implementation": "triton",
                "norm_eps": "1e-5",
                "num_heads": 4,
                "head_dim": 8,
                "expand_v": 2.0,
            },
            "swa": {"window_size": 4},
        },
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    model = JetNemotronForCausalLM(config)
    model.save(checkpoint)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["Hello world user assistant system " + " ".join(f"t{i}" for i in range(64))] * 4,
        trainers.BpeTrainer(
            vocab_size=64,
            special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        ),
    )
    tokenizer.save(str(checkpoint / "tokenizer.json"))
    (checkpoint / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|endoftext|>", '
        '"pad_token": "<|endoftext|>", "bos_token": null, "add_bos_token": false}'
    )

    from gptqmodel import GPTQModel

    loaded = GPTQModel.load(
        str(checkpoint), device="cpu", backend="torch", dtype=torch.float32
    )
    assert type(loaded.model).__module__ == "gptqmodel.models.ports.jet_nemotron.modeling_jet_nemotron"
    ids = loaded.tokenizer("Hello world", add_special_tokens=False).input_ids
    assert ids
    with torch.inference_mode():
        logits = loaded.model(torch.tensor([ids])).logits
    assert logits.shape[:2] == (1, len(ids))
    assert torch.isfinite(logits).all()
    assert not any(
        name == "transformers" or name.startswith("transformers.")
        for name in sys.modules
    )
    print("JET_WITHOUT_TRANSFORMERS_OK")
    """
)


def test_jet_nemotron_loads_without_transformers(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _BODY, str(tmp_path)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "JET_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
