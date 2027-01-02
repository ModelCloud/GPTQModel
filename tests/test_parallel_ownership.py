# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime import distributed_apply
from gptqmodel.models.ports.runtime.distributed import DistributedConfig
from gptqmodel.models.ports.runtime.distributed_parallel import get_kv_heads_per_rank


def _tiny(tied=False):
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=3, intermediate_size=64, tie_word_embeddings=tied,
    )).eval()


def test_native_overrides_are_effective_and_do_not_change_defaults():
    model = _tiny()
    resolve = distributed_apply.resolve_parallel_plans
    assert resolve(model, DistributedConfig(tp_size=2, tp_plan={}))[0] == {}
    key = "model.layers.0.self_attn.k"
    tp = resolve(model, DistributedConfig(tp_size=2, tp_plan={key: "colwise_gather_output"}))[0]
    assert tp[key] == tp[key + ".weight"] == "colwise_gather_output"
    assert resolve(model, DistributedConfig(tp_size=2))[0][key] == "colwise"
    assert tp["model.token_embedding"] == "embedding_rowwise"
    assert not hasattr(model, "_tp_plan")


@pytest.mark.parametrize("rank,tied,embedding", [(0, False, True), (1, True, False), (2, False, False), (2, True, True)])
def test_pipeline_local_tensor_targets(monkeypatch, rank, tied, embedding):
    model = _tiny(tied)
    mesh = SimpleNamespace(get_local_rank=lambda: rank, size=lambda: 3, get_group=lambda: None)
    manager = SimpleNamespace(get_mesh=lambda axes: mesh)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")

    def validate_stage(local, mesh, rules):
        assert rules
        assert all(name in set(dict(local.named_modules())) | set(dict(local.named_parameters(remove_duplicate=False)))
                   for name in rules)
        assert {int(path.split(".")[2]) for path in rules if path.startswith("model.layers.")} == {rank}
        assert ("model.token_embedding.weight" in rules) is embedding
        assert ("lm_head.weight" in rules) is (rank == 2)
        return local

    monkeypatch.setattr(distributed_apply, "apply_tensor_parallelism", validate_stage)
    distributed_apply.maybe_distribute_model(model, DistributedConfig(pp_size=3, tp_size=2), manager)
    assert isinstance(model.model.token_embedding, torch.nn.Embedding) is embedding
    assert model._pp_stage.find_rank_for_key("model.token_embedding.weight", 3, "model") == 0


def test_inference_replication_does_not_trigger_fsdp(monkeypatch):
    config = DistributedConfig(dp_replicate_size=2)
    model = _tiny()
    assert distributed_apply.resolve_parallel_plans(model, config)[2] == {}
    monkeypatch.setattr(distributed_apply, "apply_fully_sharded_data_parallelism", pytest.fail)
    distributed_apply.maybe_distribute_model(model, config, SimpleNamespace(get_mesh=lambda axes: None))


def test_mixed_kv_layouts_split_only_local_pairs():
    partial = {f"model.layers.0.self_attn.{name}": "colwise" for name in ("k", "v")}
    assert get_kv_heads_per_rank(partial, [8, 3], 2) == [4, 3]
    assert get_kv_heads_per_rank(partial, 8, 2, num_layers=2) == [4, 8]
    assert get_kv_heads_per_rank(partial, [3, 8], 2) is None
    fused = {"layers.*.self_attn.fused_qkv": "colwise", "layers.1.self_attn.fused_qkv": "colwise_rep"}
    assert get_kv_heads_per_rank(fused, [8, 8], 2) == [4, 8]
