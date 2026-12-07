# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _qwen2_bias, _worker
from tests.test_standalone_llama import test_standalone_logits_and_interleaved_greedy as _compare_checkpoint


@pytest.mark.parametrize(
    ("family", "config_name", "model_name", "overrides"),
    [
        ("mistral", "MistralConfig", "MistralForCausalLM", {"sliding_window": 3}),
        ("qwen2", "Qwen2Config", "Qwen2ForCausalLM", {"use_sliding_window": True, "sliding_window": 3, "max_window_layers": 1}),
        ("qwen3", "Qwen3Config", "Qwen3ForCausalLM", {"head_dim": 16}),
        ("gemma", "GemmaConfig", "GemmaForCausalLM", {"head_dim": 16}),
        ("gemma2", "Gemma2Config", "Gemma2ForCausalLM", {"head_dim": 16, "sliding_window": 3}),
        ("gemma3_text", "Gemma3TextConfig", "Gemma3ForCausalLM", {"head_dim": 16, "sliding_window": 3}),
        ("olmo", "OlmoConfig", "OlmoForCausalLM", {}),
        ("olmo2", "Olmo2Config", "Olmo2ForCausalLM", {}),
        ("olmo3", "Olmo3Config", "Olmo3ForCausalLM", {"sliding_window": 3}),
        ("ministral3", "Ministral3Config", "Ministral3ForCausalLM", {"head_dim": 16}),
        ("ministral", "MinistralConfig", "MinistralForCausalLM", {
            "head_dim": 16, "sliding_window": 3, "layer_types": ["sliding_attention", "full_attention"],
        }),
        ("cohere", "CohereConfig", "CohereForCausalLM", {}),
        ("granite", "GraniteConfig", "GraniteForCausalLM", {"embedding_multiplier": 1.5}),
        ("smollm3", "SmolLM3Config", "SmolLM3ForCausalLM", {
            "use_sliding_window": True, "sliding_window": 3, "no_rope_layers": [1, 0],
        }),
        ("starcoder2", "Starcoder2Config", "Starcoder2ForCausalLM", {"sliding_window": 3}),
        ("phi3", "Phi3Config", "Phi3ForCausalLM", {"sliding_window": 3, "original_max_position_embeddings": 128}),
        ("internlm3", None, None, {"head_dim": 16}),
        ("iquestcoder", None, None, {"head_dim": 16}),
        ("yi", "LlamaConfig", "LlamaForCausalLM", {"head_dim": 16}),
    ],
)
def test_dense_family_calibration_matches_production(family, config_name, model_name, overrides, tmp_path):
    import transformers

    from tests.test_llama_local_port import save_tokenizer

    torch.manual_seed(412 if family == "qwen2" else 619)
    source, packed = tmp_path / "dense", tmp_path / "packed"
    settings = dict(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        **overrides,
    )
    if config_name is None:
        from gptqmodel.models.local import _local_class, local_model_loader

        loader = local_model_loader(family)
        model = loader.from_config(_local_class(loader.config_class)(**settings))
    else:
        model = getattr(transformers, model_name)(getattr(transformers, config_name)(**settings))
    if family == "qwen2":
        with torch.no_grad():
            for i, layer in enumerate(model.model.layers):
                for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
                    bias = getattr(layer.self_attn, name).bias
                    bias.copy_(_qwen2_bias(bias, i, j))
    model.half().save_pretrained(source, max_shard_size="32KB")
    if family == "yi":
        config_file = source / "config.json"
        config_file.write_text(json.dumps({**json.loads(config_file.read_text()), "model_type": family}))
    save_tokenizer(source)
    _convert_calibrated(tmp_path)
    config = json.loads((packed / "config.json").read_text())
    assert config["model_type"] == family
    assert config["quantization_config"]["true_sequential"]
    _compare_checkpoint(packed, "cpu", tmp_path)


def _convert_calibrated(root):
    program = """
from pathlib import Path
import sys
import torch
from tests.test_standalone_llama import _block_model_dependencies
_block_model_dependencies()
from gptqmodel_torch.checkpoint import quantize_checkpoint
torch.set_num_threads(1)
root = Path(sys.argv[1])
quantize_checkpoint(root / 'dense', root / 'packed', group_size=32, checkpoint_format='gptq_v2',
                    calibration_data=[[1, 7, 4, 6], [1, 9, 6, 3, 7, 5], [2, 5, 9, 8, 7]], desc_act=True)
"""
    subprocess.run([sys.executable, "-c", program, str(root)], check=True,
                   cwd=Path(__file__).resolve().parents[1], timeout=120)


@pytest.mark.parametrize(("family", "config_name", "model_name", "options"), [
    ("bloom", "BloomConfig", "BloomForCausalLM", {"hidden_size": 96, "n_head": 6, "n_layer": 2}),
    ("gpt2", "GPT2Config", "GPT2LMHeadModel", {"n_embd": 64, "n_head": 4, "n_layer": 2, "n_positions": 128}),
    ("gpt-sw3", "GPT2Config", "GPT2LMHeadModel", {"n_embd": 64, "n_head": 4, "n_layer": 2, "n_positions": 128}),
    ("gptj", "GPTJConfig", "GPTJForCausalLM", {"n_embd": 64, "n_head": 4, "n_layer": 2, "rotary_dim": 8}),
    ("gpt_neox", "GPTNeoXConfig", "GPTNeoXForCausalLM", {
        "hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 96,
    }),
])
def test_non_llama_projection_layouts_calibrate(family, config_name, model_name, options, tmp_path):
    import transformers

    from tests.test_llama_local_port import save_tokenizer

    torch.manual_seed(31415)
    config = getattr(transformers, config_name)(vocab_size=96, pad_token_id=0, bos_token_id=1, eos_token_id=2, **options)
    model = getattr(transformers, model_name)(config).half()
    dense, packed = tmp_path / "dense", tmp_path / "packed"
    model.save_pretrained(dense, max_shard_size="40KB")
    if family != config.model_type:
        config_file = dense / "config.json"
        config_file.write_text(json.dumps({**json.loads(config_file.read_text()), "model_type": family}))
    save_tokenizer(dense)
    _convert_calibrated(tmp_path)
    reference, actual = tmp_path / "oracle.json", tmp_path / "standalone.json"
    _worker("reference", packed, "cpu", reference)
    _worker("standalone", packed, "cpu", actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    for values in load_file(actual.with_suffix(".safetensors")).values():
        torch.testing.assert_close(values, expected, atol=1e-3, rtol=2e-3)
    assert json.loads(actual.read_text()) == json.loads(reference.read_text())
