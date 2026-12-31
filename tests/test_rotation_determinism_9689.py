# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Model-wide rotation is checkpoint state, so it must be reproducible (#9689).

``rotation="random"`` and ``rotation="hadamard"`` are fused into the saved
weights. They used to draw from the process-global RNG, which made two
identical quantization runs write different packed tensors.
"""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.rotation.rotation import get_orthogonal_matrix
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize("mode", ["random", "hadamard"])
def test_rotation_matrix_is_reproducible_and_leaves_global_rng_alone(mode):
    before = torch.random.get_rng_state().clone()
    first = get_orthogonal_matrix(32, mode, "cpu")
    second = get_orthogonal_matrix(32, mode, "cpu")
    after = torch.random.get_rng_state()

    assert torch.equal(first, second)
    assert torch.equal(before, after)
    # ``device=None`` is the config default and must resolve to the CPU.
    assert torch.equal(
        get_orthogonal_matrix(16, mode, None),
        get_orthogonal_matrix(16, mode, None),
    )
    torch.testing.assert_close(
        first.T @ first,
        torch.eye(first.shape[0], dtype=first.dtype),
        rtol=0,
        atol=1e-6,
    )


def test_rotation_seed_changes_the_draw():
    assert not torch.equal(
        get_orthogonal_matrix(32, "random", "cpu", seed=0),
        get_orthogonal_matrix(32, "random", "cpu", seed=1),
    )


def _write_tiny_llama(root):
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(1234)
    LlamaForCausalLM(config).half().save(root)
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "hello": 4, "world": 5},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    ).save(root)


def _quantize_once(model_dir, rotation):
    model = GPTQModel.load(
        str(model_dir),
        quantization=QuantizeConfig(
            bits=4,
            group_size=16,
            desc_act=False,
            placement=PlacementConfig(device="cpu"),
            format=FORMAT.GPTQ_V2,
            rotation=rotation,
            offload=OffloadConfig(enabled=False),
            pack_impl="original",
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    model.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": [4, 5, 4, 5, 4, 5, 4, 5], "attention_mask": [1] * 8}],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    return {name: tensor.detach().clone() for name, tensor in model.model.state_dict().items()}


def test_random_rotation_quantization_is_reproducible(tmp_path):
    _write_tiny_llama(tmp_path)

    first = _quantize_once(tmp_path, "random")
    second = _quantize_once(tmp_path, "random")

    assert first.keys() == second.keys()
    for name in first:
        assert torch.equal(first[name], second[name]), name
