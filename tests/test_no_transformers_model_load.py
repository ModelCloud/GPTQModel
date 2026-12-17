# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A package-owned port model loads and runs without Transformers installed."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def test_package_owned_model_loads_without_transformers(tmp_path):
    program = textwrap.dedent(
        """
        import importlib.abc
        import json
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

        from gptqmodel import GPTQModel
        from gptqmodel.models.definitions.llama import LlamaQModel
        from gptqmodel.utils.hf import load_model_config

        checkpoint = Path(sys.argv[1])
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "config.json").write_text(json.dumps({
            "model_type": "llama",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "max_position_embeddings": 32,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "tie_word_embeddings": True,
        }))
        config = load_model_config(checkpoint, trust_remote_code=False)
        assert type(config).__module__.startswith("gptqmodel.models.ports.native.llama")
        source = LlamaQModel.loader.from_config(config)
        expected_embedding = source.get_input_embeddings().weight.detach().clone()
        source.save_pretrained(checkpoint)

        alphabet = list("etaoinshrdlucmfwypvbgkjqxz")
        backend = Tokenizer(models.BPE(unk_token=None))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(
            ["".join(alphabet) * 2],
            trainer=trainers.BpeTrainer(
                vocab_size=128,
                special_tokens=["<pad>", "<unk>", "<eos>"],
                initial_alphabet=alphabet,
            ),
        )
        backend.save(str(checkpoint / "tokenizer.json"))
        (checkpoint / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "TokenizersBackend",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "eos_token": "<eos>",
        }))

        loaded = GPTQModel.load(str(checkpoint), device="cpu", backend="torch", dtype=torch.float32)
        assert type(loaded.model).__module__.startswith("gptqmodel.models.ports.native.llama")
        assert torch.equal(loaded.model.get_input_embeddings().weight, expected_embedding)
        ids = loaded.tokenizer("eta", add_special_tokens=False).input_ids
        assert ids
        with torch.inference_mode():
            logits = loaded.model(torch.tensor([ids])).logits
        assert logits.shape[:2] == (1, len(ids))
        assert torch.isfinite(logits).all()
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_LOAD_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_LOAD_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
