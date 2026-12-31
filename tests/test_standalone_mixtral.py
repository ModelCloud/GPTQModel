# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Test native Mixtral expert-bank conversion and generation through both loaders."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.test_standalone_llama import _NEW_TOKENS, _PROMPTS, _worker


@pytest.fixture(scope="module", params=[None, 3], ids=["full", "sliding"])
def mixtral_sources(request, tmp_path_factory):
    from transformers import MixtralConfig, MixtralForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("mixtral")
    config = MixtralConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=request.param,
    )
    torch.manual_seed(512)
    oracle = MixtralForCausalLM(config).eval()
    source = root / "dense"
    oracle.save_pretrained(source, save_original_format=False)
    save_tokenizer(source)
    packed = root / "packed"
    _worker("convert", source, "cpu", packed)
    return source, packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_blocked_mixtral_matches_production(mixtral_sources, tmp_path, device):
    check_packed_moe(mixtral_sources[1], tmp_path, device, 2 * (4 + 3 * 4))


@torch.inference_mode()
def check_packed_moe(packed, tmp_path, device, projection_count, *, attention="eager"):
    from gptqmodel import BACKEND, AttnConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    path = tmp_path / "outputs"
    _worker("standalone", packed, device, path)
    model = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=AttnConfig(attention)
    ).model.eval()
    assert sum(isinstance(module, BaseQuantLinear) for module in model.modules()) == projection_count
    ids = torch.tensor([[1] + [(7 * i + 13) % 95 for i in range(37)]], device=device)
    expected = model(ids, use_cache=False).logits.float().cpu()
    for actual in load_file(path.with_suffix(".safetensors")).values():
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)
    generated = json.loads(path.read_text())
    for key, prompt in _PROMPTS.items():
        tokens = generated[key]
        assert len(tokens) == _NEW_TOKENS
        # Replay the actual prefix so even the steps after a rounding tie are checked.
        ids = torch.tensor([prompt + tokens], device=device)
        for step, token in enumerate(tokens, start=len(prompt)):
            scores = model(ids[:, :step], use_cache=False).logits[0, -1]
            assert 0 <= token < scores.numel()
            best = scores.max()
            # Packed FP16 projections can move a tied score by one representable value.
            if model.config.model_type == "mixtral":
                assert scores[token] >= torch.nextafter(best, best.new_tensor(-torch.inf)), (key, step, token, best)
            else:
                assert token == scores.argmax().item(), (key, step, token, best)


def test_mixtral_split_experts_and_alias_conflicts(mixtral_sources, tmp_path):
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    source, packed = mixtral_sources
    split = tmp_path / "split"
    split.mkdir()
    (split / "config.json").write_bytes((source / "config.json").read_bytes())
    tensors = {}
    for name, tensor in checkpoint_tensors(source):
        name = name.replace(".mlp.", ".block_sparse_moe.")
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            prefix, _, projection = name.rpartition(".")
            for expert, weights in enumerate(tensor):
                if projection == "gate_up_proj":
                    first, third = weights.chunk(2, dim=0)
                    tensors[f"{prefix}.{expert}.w1.weight"] = first.contiguous().clone()
                    tensors[f"{prefix}.{expert}.w3.weight"] = third.contiguous().clone()
                else:
                    tensors[f"{prefix}.{expert}.w2.weight"] = weights.contiguous().clone()
        else:
            tensors[name] = tensor
    save_file(tensors, split / "model.safetensors")
    packed_split = quantize_checkpoint(split, tmp_path / "packed_split", group_size=32)
    a, b = dict(checkpoint_tensors(packed)), dict(checkpoint_tensors(packed_split))
    assert set(a) == set(b)
    assert all(torch.equal(a[name], b[name]) for name in a)
    key = "model.layers.0.block_sparse_moe.experts.0.w1.weight"
    tensors["model.layers.0.mlp.experts.0.gate_proj.weight"] = tensors[key].clone()
    save_file(tensors, split / "model.safetensors")
    with pytest.raises(ValueError, match="Conflicting Mixtral checkpoint aliases"):
        quantize_checkpoint(split, tmp_path / "ambiguous", group_size=32)


@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
@torch.inference_mode()
def test_mixtral_gptq_projection_formats(mixtral_sources, tmp_path, checkpoint_format):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source, _ = mixtral_sources
    path = quantize_checkpoint(
        source, tmp_path / checkpoint_format, group_size=32, checkpoint_format=checkpoint_format
    )
    standalone = load_checkpoint(path, dtype=torch.float16)
    oracle = GPTQModel.load(
        str(path), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    ids = torch.tensor([[1, 3, 9, 12, 32, 85], [4, 9, 5, 24, 62, 14]])
    torch.testing.assert_close(standalone(ids).logits, oracle(ids, use_cache=False).logits, atol=1e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_mixtral_equal_router_scores_resolve_by_expert_index(device):
    from torch import nn

    from gptqmodel.models.ports.native.mixtral.configuration_mixtral import MixtralConfig
    from gptqmodel.models.ports.native.mixtral.modeling_mixtral import MixtralTopKRouter
    from gptqmodel_torch.mixtral import SparseExpertMLP
    from gptqmodel_torch.router_loss import load_balancing_loss_func

    config = {
        "hidden_size": 16,
        "intermediate_size": 16,
        "local_experts": 4,
        "experts_per_token": 2,
        "quantization_config": {"quant_method": "awq"},
    }
    moe = SparseExpertMLP(config, 16).eval().to(device)
    # Vary the expert outputs while all router logits are exactly equal.
    with torch.no_grad():
        moe.router.weight.zero_()
        native = MixtralTopKRouter(MixtralConfig(hidden_size=16, num_local_experts=4, num_experts_per_tok=2)).to(device)
        native.weight.copy_(moe.router.weight)
        inputs = torch.ones(6, 16, device=device)
        logits, weights, indices = native(inputs)
        torch.testing.assert_close((weights, indices), moe.route(logits))
        # A second, nonuniform row makes the first row's tie choice observable in the loss.
        logits[1, :2] = 2
        loss = load_balancing_loss_func((logits[:2],), 4, 2, stable=True)
        torch.testing.assert_close(loss, logits[:2].softmax(-1)[:, :2].sum(-1).mean() * 4)
        for index in range(4):
            expert = nn.Linear(16, 16, bias=False, device=device)
            expert.weight.copy_(torch.eye(16, device=device) * (1 + index))
            moe.experts[index] = expert
        x = torch.ones(2, 3, 16, device=device)
        torch.testing.assert_close(moe(x), 1.5 * x, rtol=0, atol=0)
