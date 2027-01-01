# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A native EXL3 save preserves its live source and declared auxiliary state."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import (
    CalibrationConfig,
    DtypeConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    SaveConfig,
    ShardConfig,
)
from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from gptqmodel.models.ports.native.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from gptqmodel.quantization import EXL3Config
from tests.tiny_remote_models import build_wordlevel_tokenizer


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA EXL3 quantization")

MTP = "mtp.fc.weight"
PRUNED_WEIGHT = "model.layers.9.self_attn.q.weight"


def _add_auxiliary_weights(source):
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shard_name = index["weight_map"]["lm_head.weight"]
    path = source / shard_name
    tensors = load_file(path)
    auxiliary = torch.arange(16, dtype=torch.float16).reshape(4, 4)
    tensors[MTP] = auxiliary
    tensors[PRUNED_WEIGHT] = torch.full((128, 128), 2.0, dtype=torch.float16)
    save_file(tensors, path, metadata={"format": "pt"})
    index["weight_map"].update(dict.fromkeys((MTP, PRUNED_WEIGHT), shard_name))
    index_path.write_text(json.dumps(index))
    return auxiliary


@pytest.fixture
def exl3_source(tmp_path):
    source = tmp_path / "source"
    config = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        layer_types=["full_attention"],
        max_position_embeddings=32,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=3,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        Qwen3_5ForCausalLM(config).eval().half().save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=10_000)))
    build_wordlevel_tokenizer(128).save(source)
    expected = _add_auxiliary_weights(source)

    qcfg = EXL3Config(bits=3, offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')))
    model = GPTQModel.load(str(source), quantization=qcfg, placement=PlacementConfig(device="cuda:0"), dtypes=DtypeConfig(compute=torch.float16))
    tokens = torch.randint(4, 128, (8, 32), generator=torch.Generator().manual_seed(119)).tolist()
    dataset = [{"input_ids": row, "attention_mask": [1] * len(row)} for row in tokens]
    model.quantize(CalibrationConfig(dataset=dataset, batch_size=2))
    assert model.checkpoint_source is not None
    return source, model, expected


def test_passthrough_rejected_save_preserves_original_checkpoint(exl3_source, tmp_path):
    source, model, _ = exl3_source
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}

    with pytest.raises(ValueError, match="inside the export directory"):
        model.save(str(source), config=SaveConfig(shard=ShardConfig(layout="single")))

    assert {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()} == before
    output = tmp_path / "retry"
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout="single")))
    assert (output / "model.safetensors").is_file()


def test_passthrough_preserves_only_declared_auxiliary_weights(exl3_source, tmp_path):
    source, model, expected = exl3_source
    output = tmp_path / "export"
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout="single")))
    tensors = load_file(output / "model.safetensors")

    assert MTP in tensors
    assert torch.equal(tensors[MTP], expected)
    assert PRUNED_WEIGHT not in tensors
    assert "model.layers.0.self_attn.q.trellis" in tensors
