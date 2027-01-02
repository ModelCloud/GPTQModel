# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check multi-stream transport and exact routed reductions with two real Gloo ranks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from gptqmodel import DistributedConfig, DistributedInference, ParallelContext, ParallelTopology
from gptqmodel.distributed import resolve_inference_plan
from gptqmodel.models.ports.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from gptqmodel.models.ports.runtime.moe import decode_experts


_TEXT = {
    "vocab_size": 40, "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 2,
    "hc_count": 2, "hc_lowrank": 8, "layer_types": ["linear_attention", "linear_attention", "indexed_attention"],
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8, "indexer_budget": 4,
    "indexer_compress_ratio": 2, "eos_token_id": 2, "pad_token_id": 0,
    "rope_parameters": {
        "rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": .5, "mrope_section": [1, 1, 0],
    },
}



def model(experts=4):
    torch.manual_seed(91)
    config = Qwen4MoeTextConfig(
        **_TEXT, moe_intermediate_size=24, shared_expert_intermediate_size=24, num_experts=experts,
        num_experts_per_tok=2, ple_layer_ids=[2], ple_embed_dim=16, ple_conv_kernel_size=2,
        heads_per_ngram=2, ngram_vocab_size_base=48, ngram_size=3,
        make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1,
    )
    instance = Qwen4MoeForCausalLM(config).eval()
    instance.set_experts_implementation("grouped_mm")
    return instance


def test_whole_expert_plan_rejects_uneven_partition():
    topology = ParallelTopology.from_config(DistributedConfig("tensor", 2), world_size=2, rank=0)
    with pytest.raises(ValueError, match="Whole experts"):
        resolve_inference_plan(model(3), topology)


@torch.inference_mode()
def worker(rank, init):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init, timeout=timedelta(seconds=60))
    try:
        oracle = model()
        ids = torch.tensor([[3, 5, 7, 4], [4, 3, 5, 8]])
        tokens = ids
        cache = None
        expected = []
        for step in range(4):
            out = oracle(input_ids=tokens if not step else tokens[:, -1:], cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.cache
            expected.append(out.logits)
            tokens = torch.cat((tokens, out.logits.argmax(-1)), dim=1)
        for mode in ("tensor", "pipeline"):
            ctx = ParallelContext.create(DistributedConfig(mode, 2), device="cpu")
            engine = DistributedInference(model(), ctx)
            assert engine.rank_report()["model_storage_bytes"] > 0
            torch.testing.assert_close(engine.forward(ids), expected[0], rtol=0, atol=0)
            torch.testing.assert_close(engine.generate(ids, max_new_tokens=4), tokens)
            if mode == "tensor":
                bank = engine.model.model.layers[0].mlp.experts
                original = oracle.model.layers[0].mlp.experts
                assert bank.down.shape[0] == 2
                x = torch.randn(2, 32)
                weights = torch.tensor([[.3, .7], [.4, .6]])
                for selected in ([[0, 1], [1, 0]], [[0, 3], [2, 1]]):
                    routes = torch.tensor(selected)
                    torch.testing.assert_close(bank(x, routes, weights), original(x, routes, weights), rtol=0, atol=0)
                    with decode_experts(engine.model.config):
                        actual = bank(x, routes, weights)
                    with decode_experts(oracle.config):
                        reference = original(x, routes, weights)
                    torch.testing.assert_close(actual, reference)
            ctx.close()
    finally:
        dist.destroy_process_group()


def test_distributed_moe_matches_native(tmp_path):
    torch.multiprocessing.spawn(worker, args=((tmp_path / "group").as_uri(),), nprocs=2)


def test_prepare_affine_group_and_conv(tmp_path):
    import json

    from safetensors.torch import save_file

    from gptqmodel.distributed.qwen4_checkpoint import _depthwise_filter
    from gptqmodel.weight_loader.session import CheckpointSession
    from scripts.prepare_qwen4_moe import prepare

    source = tmp_path / "source"
    source.mkdir()
    config = {
        "text_config": {"model_type": "qwen4_moe_text"},
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    }
    (source / "config.json").write_text(json.dumps(config))
    conv = torch.arange(8, dtype=torch.bfloat16).view(2, 4, 1)
    save_file({
        "lm_head.weight": torch.full((1, 16), 0x76543210, dtype=torch.uint32),
        "lm_head.scales": torch.tensor([[1., 0.5]], dtype=torch.bfloat16),
        "lm_head.biases": torch.tensor([[2., -1.]], dtype=torch.bfloat16),
        "model.layers.0.linear_attn.conv1d.weight": conv,
    }, source / "model.safetensors")
    destination = tmp_path / "prepared"
    prepare(source, destination, "cpu")
    checkpoint = CheckpointSession(destination)
    codes = torch.arange(8, dtype=torch.bfloat16).repeat(1, 8)
    expected = torch.cat((codes + 2, codes * 0.5 - 1), dim=1)
    torch.testing.assert_close(checkpoint.ref("lm_head.weight").load(), expected)
    stored = checkpoint.ref("model.layers.0.linear_attn.conv1d.weight").load()
    restored = _depthwise_filter(stored)
    torch.testing.assert_close(restored, conv.transpose(1, 2), check_stride=True)


def test_mixed_partition_uses_declared_bank_and_cache_ownership():
    from gptqmodel_torch.stage_traits import LayerPartition

    net = model()
    dense, renamed, indexed = net.base_model.layers
    dense.mlp = torch.nn.Identity()
    dense.layer_partition = LayerPartition(kv_heads=0)
    renamed.routes = renamed.mlp.experts
    del renamed.mlp
    renamed.layer_partition = LayerPartition(kv_heads=0, expert_bank="routes")
    indexed.attention = indexed.self_attn
    del indexed.self_attn
    topo = ParallelTopology.from_config(DistributedConfig("tensor", 2), world_size=2, rank=0)
    plan = resolve_inference_plan(net, topo)
    assert plan.residual.streams == 2
    assert plan.kv_heads == (0, 0, 2)
    assert len(plan.projections) == 4
    assert plan.projections[0].path == "model.layers.1.routes.gate_up_proj"
