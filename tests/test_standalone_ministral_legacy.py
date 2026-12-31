# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker
from tests.test_standalone_llama import test_standalone_logits_and_interleaved_greedy as _compare_checkpoint
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture(scope="module")
def legacy_checkpoint(tmp_path_factory):
    from gptqmodel.models.ports.decoder_variants.configuration import MinistralConfig
    from gptqmodel.models.ports.decoder_variants.modeling import MinistralForCausalLM

    folder = tmp_path_factory.mktemp("ministral-legacy")
    source, packed = folder / "source", folder / "packed"
    config = MinistralConfig(vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, sliding_window=3,
                              layer_types=["sliding_attention", "full_attention"])
    torch.manual_seed(267)
    MinistralForCausalLM(config).half().save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    path = source / "config.json"
    metadata = json.loads(path.read_text())
    metadata.update(model_type="mistral", architectures=["MistralForCausalLM"])
    path.write_text(json.dumps(metadata))
    write_tiny_tokenizer(source, vocab_size=96)
    _worker("convert", source, "cpu", packed)
    assert json.loads((packed / "config.json").read_text())["model_type"] == "ministral"
    return packed


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_alternating_legacy_ministral(legacy_checkpoint, tmp_path, device):
    _compare_checkpoint(legacy_checkpoint, device, tmp_path)
