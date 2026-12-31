# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned model load and quantization work without Transformers installed."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]

_PRELUDE = textwrap.dedent(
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
    from gptqmodel.quantization import OffloadConfig, QuantizeConfig
    from gptqmodel.utils.loading import load_model_config

    def create_tiny_llama_checkpoint(checkpoint):
        checkpoint = Path(checkpoint)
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
        source = LlamaQModel.loader.build(config)
        expected_embedding = source.get_input_embeddings().weight.detach().clone()
        source.save(dst=checkpoint)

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
        return expected_embedding
    """
)

_LOAD_BODY = textwrap.dedent(
    """
    checkpoint = Path(sys.argv[1])
    expected_embedding = create_tiny_llama_checkpoint(checkpoint)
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

_CONSTRUCTION_BODY = textwrap.dedent(
    """
    from gptqmodel.utils import loading

    assert "suspend_hf_weight_init" not in vars(loading)
    init_normal = torch.nn.init.normal_
    linear = torch.nn.Linear(8, 8)
    assert torch.nn.init.normal_ is init_normal
    assert torch.isfinite(linear.weight).all()
    tensor = torch.zeros(8)
    torch.nn.init.normal_(tensor)
    assert tensor.abs().sum() > 0
    assert not any(
        name == "transformers" or name.startswith("transformers.") for name in sys.modules
    )
    print("WITHOUT_TRANSFORMERS_CONSTRUCTION_OK")
    """
)

_QUANTIZE_BODY = textwrap.dedent(
    """
    checkpoint = Path(sys.argv[1])
    create_tiny_llama_checkpoint(checkpoint)
    loaded = GPTQModel.load(
        str(checkpoint),
        device="cpu",
        backend="torch",
        dtype=torch.float32,
        quantization=QuantizeConfig(bits=4, group_size=16, offload=OffloadConfig(enabled=False)),
    )
    assert type(loaded.model).__module__.startswith("gptqmodel.models.ports.native.llama")
    ids = loaded.tokenizer("eta", add_special_tokens=False).input_ids
    assert ids
    with torch.inference_mode():
        logits = loaded.model(torch.tensor([ids])).logits
    assert logits.shape[:2] == (1, len(ids))
    assert torch.isfinite(logits).all()
    assert not any(
        name == "transformers" or name.startswith("transformers.") for name in sys.modules
    )
    print("WITHOUT_TRANSFORMERS_QUANTIZE_OK")
    """
)

_RTN_SAVE_RELOAD_BODY = textwrap.dedent(
    """
    from gptqmodel.quantization.config import OffloadConfig, RTNConfig

    checkpoint = Path(sys.argv[1]) / "source"
    exported = Path(sys.argv[1]) / "quantized"
    create_tiny_llama_checkpoint(checkpoint)
    loaded = GPTQModel.load(
        str(checkpoint),
        device="cpu",
        backend="torch",
        dtype=torch.float32,
        quantization=RTNConfig(bits=4, group_size=16, offload=OffloadConfig(enabled=False)),
    )
    loaded.quantize()
    assert loaded.quantized
    loaded.save(dst=str(exported))

    reloaded = GPTQModel.load(src=str(exported), device="cpu", backend="torch")
    ids = reloaded.tokenizer("eta", add_special_tokens=False).input_ids
    assert ids
    with torch.inference_mode():
        logits = reloaded.model(torch.tensor([ids])).logits
    assert logits.shape[:2] == (1, len(ids))
    assert torch.isfinite(logits).all()
    assert not any(
        name == "transformers" or name.startswith("transformers.") for name in sys.modules
    )
    print("WITHOUT_TRANSFORMERS_RTN_ROUNDTRIP_OK")
    """
)


def _run_without_transformers(body, tmp_path, expected):
    program = _PRELUDE + body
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
    assert result.returncode == 0 and expected in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_package_owned_model_loads_without_transformers(tmp_path):
    _run_without_transformers(_LOAD_BODY, tmp_path, "WITHOUT_TRANSFORMERS_LOAD_OK")


def test_construction_without_transformers_leaves_torch_init_untouched(tmp_path):
    _run_without_transformers(
        _CONSTRUCTION_BODY, tmp_path, "WITHOUT_TRANSFORMERS_CONSTRUCTION_OK"
    )


def test_package_owned_model_quantizes_without_transformers(tmp_path):
    _run_without_transformers(_QUANTIZE_BODY, tmp_path, "WITHOUT_TRANSFORMERS_QUANTIZE_OK")


def test_package_owned_rtn_save_and_reload_without_transformers(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    _run_without_transformers(
        _RTN_SAVE_RELOAD_BODY,
        tmp_path,
        "WITHOUT_TRANSFORMERS_RTN_ROUNDTRIP_OK",
    )
