# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite expert bank formats, shared branch, and standalone token decoding."""

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["granitemoe", "granitemoeshared"])
def granite_moe_source(request, tmp_path_factory):
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    from gptqmodel.models.ports.granitemoeshared import GraniteMoeSharedConfig, GraniteMoeSharedForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp(request.param)
    shared = request.param == "granitemoeshared"
    cls, config_cls = (
        (GraniteMoeSharedForCausalLM, GraniteMoeSharedConfig) if shared else (GraniteMoeForCausalLM, GraniteMoeConfig)
    )
    config = config_cls(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        embedding_multiplier=2.1,
        logits_scaling=0.85,
        residual_multiplier=0.4,
        attention_multiplier=0.35,
        attention_bias=True,
        **({"shared_intermediate_size": 128} if shared else {}),
    )
    torch.manual_seed(49)
    model = cls(config).half().eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith(".bias"):
                value.uniform_(-0.07, 0.07)
    source = root / "source"
    model.save_pretrained(source, max_shard_size="96KB", save_original_format=not shared)
    save_tokenizer(source)
    if not shared:
        model.save_pretrained(root / "fused", max_shard_size="96KB", save_original_format=False)
    return source, shared


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def granite_moe_checkpoint(granite_moe_source, request):
    source, shared = granite_moe_source
    packed = source.parent / request.param
    _worker(request.param, source, "cpu", packed)
    return packed, 2 * (4 + 4 * 3 + (2 if shared else 0))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_granite_moe_packed_logits_and_generation(granite_moe_checkpoint, tmp_path, device):
    packed, count = granite_moe_checkpoint
    check_packed_moe(packed, tmp_path, device, count)


def test_original_expert_banks_match_fused(granite_moe_source, tmp_path):
    from safetensors.torch import save_file

    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    source, shared = granite_moe_source
    legacy_source, fused_source = source, source.parent / "fused"
    if shared:
        # Earliest Granite checkpoints name the three-dimensional expert banks after
        # their input/output linear, and nest the router under "layer".
        fused_source = source
        legacy_source = tmp_path / "original"
        legacy_source.mkdir()
        (legacy_source / "config.json").write_bytes((source / "config.json").read_bytes())
        weights = {}
        for name, value in checkpoint_tensors(source):
            name = name.replace(".block_sparse_moe.experts.gate_up_proj", ".block_sparse_moe.input_linear.weight")
            name = name.replace(".block_sparse_moe.experts.down_proj", ".block_sparse_moe.output_linear.weight")
            name = name.replace(".block_sparse_moe.router.weight", ".block_sparse_moe.router.layer.weight")
            weights[name] = value
        save_file(weights, legacy_source / "model.safetensors")
    legacy = quantize_checkpoint(legacy_source, tmp_path / "legacy", group_size=32)
    native = quantize_checkpoint(fused_source, tmp_path / "native", group_size=32)
    left, right = dict(checkpoint_tensors(legacy)), dict(checkpoint_tensors(native))
    assert left.keys() == right.keys()
    assert all(torch.equal(left[key], right[key]) for key in left)
