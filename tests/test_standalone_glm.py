# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production and Torch-only parity for packed GLM and GLM-4 checkpoints."""


import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module", params=["glm_awq", "glm_calibrated", "glm4_awq", "glm4_calibrated"], ids=str)
def glm_checkpoint(request, tmp_path_factory):
    from huggingface_hub import save_torch_state_dict
    from tokenizers import Tokenizer, models
    from transformers import Glm4Config, Glm4ForCausalLM, GlmConfig, GlmForCausalLM, PreTrainedTokenizerFast

    family, mode = request.param.split("_")
    config_cls, model_cls = (Glm4Config, Glm4ForCausalLM) if family == "glm4" else (GlmConfig, GlmForCausalLM)

    root = tmp_path_factory.mktemp("glm")
    dense, packed = root / "dense", root / "packed"
    config = config_cls(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        head_dim=16,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 8000.0,
            "partial_rotary_factor": 0.5 if mode == "awq" else 0.75,
        },
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1.5625e-7,
        attention_bias=mode == "awq",
        tie_word_embeddings=mode == "awq",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(27182)
        model = model_cls(config).half().eval()
        for name, parameter in model.named_parameters():
            if "norm.weight" in name:
                parameter.uniform_(0.5, 1.5)
            elif name.endswith(".bias"):
                parameter.uniform_(-0.04, 0.04)
        model.save_pretrained(dense, max_shard_size="40KB")
    vocab = {str(i): i for i in range(config.vocab_size)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(dense)
    _worker("convert" if mode == "awq" else "calibrate_gptq_v2", dense, "cpu", packed)
    state = load_file(packed / "model.safetensors")
    # The standalone runtime writes the canonical ``mlp.gate`` slot.
    assert any(key.endswith(".mlp.gate.qweight") for key in state)
    assert all(".gate_up_proj." not in key for key in state)
    save_torch_state_dict(state, packed, max_shard_size="16KB", metadata={"format": "pt"})
    assert (packed / "model.safetensors.index.json").is_file()
    return packed


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_glm_packed_logits_and_interleaved_greedy(glm_checkpoint, device, tmp_path):
    reference, actual = tmp_path / "oracle.json", tmp_path / "torch.json"
    _worker("reference", glm_checkpoint, device, reference)
    _worker("standalone", glm_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)
