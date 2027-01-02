# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel.distributed.loader import load_distributed_checkpoint
from gptqmodel.distributed.topology import ParallelContext, ParallelTopology
from gptqmodel.models.ports.native.auto import NativeConfig, NativeForCausalLM
from gptqmodel.weight_loader.filebacked import write_safetensors
from gptqmodel.weight_loader.reader import TensorRef
from gptqmodel.weight_loader.session import CheckpointSession


def _context(rank=0, tp=1, pp=1):
    return ParallelContext(ParallelTopology(1, tp, pp, tp * pp, rank), torch.device("cpu"))


def _checkpoint(path, family, *, tied=True):
    config = NativeConfig.build(
        family, hidden_size=16, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        vocab_size=32, intermediate_size=32, head_dim=4, tie_word_embeddings=tied, attention_bias=True,
    )
    model = NativeForCausalLM.build(config).eval()
    config.save(path)
    tensors = {}
    for name, value in model.state_dict().items():
        if tied and name == "lm_head.weight":
            continue
        name = name.replace(".token_embedding.", ".embed_tokens.").replace(".q.", ".q_proj.")
        tensors[name] = value
    return model, tensors


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("tied", [True, False])
def test_checkpoint_logits_and_buffer_materialization(tmp_path, family, tied):
    original, tensors = _checkpoint(tmp_path, family, tied=tied)
    write_safetensors(tmp_path / "model.safetensors", tensors)
    model = load_distributed_checkpoint(tmp_path, _context()).model
    assert (model.lm_head.weight is model.model.token_embedding.weight) == tied
    assert all(not x.is_meta for x in model.buffers())
    ids = torch.tensor([[1, 7, 14, 2]])
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, original(ids).logits)


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_pipeline_reads_only_local_layer_and_tensor_slice(tmp_path, family, rank, monkeypatch):
    original, tensors = _checkpoint(tmp_path, family)
    stage, lane = divmod(rank, 2)
    names = {key: ("remote.safetensors" if f".layers.{1 - stage}." in key else "local.safetensors")
             for key in tensors}
    write_safetensors(tmp_path / "local.safetensors",
                      {k: v for k, v in tensors.items() if names[k] == "local.safetensors"})
    write_safetensors(tmp_path / "remote.safetensors",
                      {k: v for k, v in tensors.items() if names[k] == "remote.safetensors"})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    read = CheckpointSession.ref

    def local_only(session, name):
        assert names[name] == "local.safetensors"
        return read(session, name)

    load = TensorRef.load
    rows = {}

    def record_slice(ref, **kwargs):
        rows[ref.name] = kwargs.get("rows")
        return load(ref, **kwargs)

    monkeypatch.setattr(TensorRef, "load", record_slice)
    monkeypatch.setattr(CheckpointSession, "ref", local_only)
    model = load_distributed_checkpoint(tmp_path, _context(rank, 2, 2), dtype=torch.bfloat16).model
    assert rows[f"model.layers.{stage}.self_attn.q_proj.weight"] == (lane * 8, lane * 8 + 8)
    expected = original.model.layers[stage]
    actual = model.model.layers[stage]
    for orig, part, axis in (
        (expected.self_attn.q.weight, actual.self_attn.q.weight, 0),
        (expected.self_attn.q.bias, actual.self_attn.q.bias, 0),
        (expected.mlp.down.weight, actual.mlp.down.weight, 1),
    ):
        torch.testing.assert_close(part, orig.chunk(2, axis)[lane].bfloat16())
        assert part.untyped_storage().nbytes() == part.numel() * part.element_size()
    endpoint = model.lm_head if stage else model.model.token_embedding
    torch.testing.assert_close(endpoint.weight, original.model.token_embedding.weight.bfloat16())
    assert all(not p.is_meta for p in model.parameters())


def test_missing_local_weight_is_rejected(tmp_path):
    _, tensors = _checkpoint(tmp_path, "llama")
    del tensors["model.layers.0.self_attn.q_proj.weight"]
    write_safetensors(tmp_path / "model.safetensors", tensors)
    with pytest.raises(ValueError, match="Missing local checkpoint weight"):
        load_distributed_checkpoint(tmp_path, _context())


def _moe_checkpoint(path):
    config = NativeConfig.build(
        "qwen3_moe", hidden_size=16, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        vocab_size=32, intermediate_size=32, head_dim=4, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=12, tie_word_embeddings=False,
    )
    model = NativeForCausalLM.build(config).eval()
    config.save(path)
    tensors = {}
    for key, tensor in model.state_dict().items():
        if ".experts." not in key:
            tensors[key.replace(".mlp.router.", ".mlp.gate.")] = tensor
            continue
        prefix, projection = key.rsplit(".", 1)
        parts = ("gate", "up") if projection == "gate_up_proj" else ("down",)
        for index, expert in enumerate(tensor):
            for part, value in zip(parts, expert.chunk(len(parts), dim=0), strict=True):
                tensors[f"{prefix}.{index}.{part}_proj.weight"] = value.clone()
    return model, tensors


@pytest.mark.parametrize("tp,pp,rank", [(1, 1, 0), (2, 2, 0), (2, 2, 3)])
def test_stream_split_experts_directly_into_local_banks(tmp_path, tp, pp, rank, monkeypatch):
    original, tensors = _moe_checkpoint(tmp_path)
    write_safetensors(tmp_path / "model.safetensors", tensors)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    read = TensorRef.load
    rows = {}

    def record_slice(ref, **kwargs):
        rows[ref.name] = kwargs.get("rows")
        return read(ref, **kwargs)

    monkeypatch.setattr(TensorRef, "load", record_slice)
    model = load_distributed_checkpoint(tmp_path, _context(rank, tp, pp)).model
    stage, lane = divmod(rank, tp)
    expected = original.model.layers[stage].mlp
    local = model.model.layers[stage].mlp
    gate, up = expected.experts.gate_up_proj.chunk(2, dim=1)
    fused = torch.cat((gate.chunk(tp, 1)[lane], up.chunk(tp, 1)[lane]), dim=1)
    torch.testing.assert_close(local.experts.gate_up_proj, fused, rtol=0, atol=0)
    torch.testing.assert_close(local.experts.down, expected.experts.down.chunk(tp, 2)[lane], rtol=0, atol=0)
    torch.testing.assert_close(local.router.weight, expected.router.weight, rtol=0, atol=0)
    if pp > 1:
        assert not any(f".layers.{1 - stage}." in name for name in rows)
        assert rows[f"model.layers.{stage}.mlp.experts.0.gate_proj.weight"] == (lane * 6, lane * 6 + 6)
    else:
        ids = torch.tensor([[2, 1, 5]])
        with torch.no_grad():
            torch.testing.assert_close(model(ids).logits, original(ids).logits)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_incomplete_expert_bank_rejected(tmp_path):
    _, tensors = _moe_checkpoint(tmp_path)
    del tensors["model.layers.0.mlp.experts.1.gate_proj.weight"]
    write_safetensors(tmp_path / "model.safetensors", tensors)
    with pytest.raises(ValueError, match="Incomplete expert projections"):
        load_distributed_checkpoint(tmp_path, _context())
