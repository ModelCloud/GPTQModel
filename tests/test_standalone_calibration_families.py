# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.test_standalone_llama import _qwen2_bias
from tests.test_standalone_llama import test_standalone_logits_and_interleaved_greedy as _compare_checkpoint


@pytest.mark.parametrize(
    ("family", "config_name", "model_name", "overrides"),
    [
        ("mistral", "MistralConfig", "MistralForCausalLM", {"sliding_window": 3}),
        ("qwen2", "Qwen2Config", "Qwen2ForCausalLM", {"use_sliding_window": True, "sliding_window": 3, "max_window_layers": 1}),
        ("qwen3", "Qwen3Config", "Qwen3ForCausalLM", {"head_dim": 16}),
        ("gemma2", "Gemma2Config", "Gemma2ForCausalLM", {"head_dim": 16, "sliding_window": 3}),
        ("olmo3", "Olmo3Config", "Olmo3ForCausalLM", {"sliding_window": 3}),
        ("ministral3", "Ministral3Config", "Ministral3ForCausalLM", {"head_dim": 16}),
    ],
)
def test_dense_family_calibration_matches_production(family, config_name, model_name, overrides, tmp_path):
    import transformers

    from tests.test_llama_local_port import save_tokenizer

    torch.manual_seed(412 if family == "qwen2" else 619)
    source, packed = tmp_path / "dense", tmp_path / "packed"
    config = getattr(transformers, config_name)(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        **overrides,
    )
    model = getattr(transformers, model_name)(config)
    if family == "qwen2":
        with torch.no_grad():
            for i, layer in enumerate(model.model.layers):
                for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
                    bias = getattr(layer.self_attn, name).bias
                    bias.copy_(_qwen2_bias(bias, i, j))
    model.half().save_pretrained(source, max_shard_size="32KB")
    save_tokenizer(source)
    program = """
from pathlib import Path
import sys
from tests.test_standalone_llama import _block_model_dependencies
_block_model_dependencies()
from gptqmodel_torch.checkpoint import quantize_checkpoint
root = Path(sys.argv[1])
quantize_checkpoint(root / 'dense', root / 'packed', group_size=32, checkpoint_format='gptq_v2',
                    calibration_data=[[1, 7, 4, 6], [1, 9, 6, 3, 7, 5], [2, 5, 9, 8, 7]], desc_act=True)
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True,
                   cwd=Path(__file__).resolve().parents[1], timeout=120)
    config = json.loads((packed / "config.json").read_text())
    assert config["model_type"] == family
    assert config["quantization_config"]["true_sequential"]
    _compare_checkpoint(packed, "cpu", tmp_path)
