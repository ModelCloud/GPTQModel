# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""K-EXAONE split expert checkpoint conversion and continuous decoding."""

import json
from shutil import copytree

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_llama import _NEW_TOKENS, _PROMPTS, _worker, convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from gptqmodel.models.ports.exaone_moe import ExaoneMoeConfig, ExaoneMoeForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    config = ExaoneMoeConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2, sliding_window=3,
        layer_types=["sliding_attention", "full_attention"], mlp_layer_types=["dense", "sparse"],
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(911)
    model = ExaoneMoeForCausalLM(config).bfloat16().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.6, 1.4)
            layer.self_attn.k_norm.weight.uniform_(0.6, 1.4)
        gate = model.model.layers[1].mlp.router.float()
        gate.e_score_correction_bias.copy_(torch.linspace(-0.1, 0.15, 4) + 3e-5)
    root = tmp_path_factory.mktemp("k-exaone")
    fused = root / "fused"
    model.save(fused, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="35KB")), save_original_format=False)
    save_tokenizer(fused)
    path = root / "split"
    path.mkdir()
    for item in fused.iterdir():
        if not item.name.startswith("model"):
            (path / item.name).write_bytes(item.read_bytes())
    cfg = path / "config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "sliding_windows": [3, 0], "num_nextn_predict_layers": 1}))

    weights = {}
    for name, tensor in checkpoint_tensors(fused):
        prefix, _, leaf = name.rpartition(".")
        if ".experts." in name:
            for index, expert in enumerate(tensor):
                if leaf == "gate_up_proj":
                    first, second = expert.chunk(2)
                    weights[f"{prefix}.{index}.gate_proj.weight"] = first.clone()
                    weights[f"{prefix}.{index}.up_proj.weight"] = second.clone()
                else:
                    weights[f"{prefix}.{index}.down_proj.weight"] = expert.clone()
        else:
            weights[name.replace(".router.e_score_correction_bias", ".e_score_correction_bias")] = tensor
    weights["mtp.fc.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
    save_file(weights, path / "model.safetensors")
    return fused, path


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(source, request):
    fused, split = source
    folder = fused.parent
    path = convert_sharded(fused, folder / request.param, request.param)
    formats = {"convert": "gemm", "convert_gptq_v2": "gptq_v2"}
    alternate = quantize_checkpoint(split, folder / f"{request.param}-split", group_size=32,
                                   checkpoint_format=formats[request.param])
    tensors = dict(checkpoint_tensors(alternate))
    torch.testing.assert_close(tensors.pop("mtp.fc.weight"), dict(checkpoint_tensors(split))["mtp.fc.weight"],
                               atol=0, rtol=0)
    canonical = dict(checkpoint_tensors(path))
    assert canonical.keys() == tensors.keys()
    assert all(torch.equal(tensor, tensors[key]) for key, tensor in canonical.items())
    return path


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_exaone_moe_packed_paged_parity(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 4 * 2 + 3 * (1 + 4 + 1), attention="sdpa")
    model = load_checkpoint(packed, device=device)
    router = model.model.layers[1].mlp.router
    assert router.weight.dtype == router.e_score_correction_bias.dtype == torch.float32
    assert model.layer_windows == (3, None)


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed_v2(source, request):
    fused, split = source
    path = fused.parent / "v2"
    path.mkdir(exist_ok=True)
    config = json.loads((split / "config.json").read_text())
    config.update(
        num_hidden_layers=3, mlp_layer_types=["dense", "sparse", "dense"],
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        sliding_windows=[0, 3, 7], swiglu_limits=[0.0, 0.08, 0.0],
    )
    config.pop("sliding_window", None)
    (path / "config.json").write_text(json.dumps(config))
    weights = dict(checkpoint_tensors(split))
    weights.update({
        name.replace("layers.0.", "layers.2."): tensor.clone()
        for name, tensor in weights.items() if name.startswith("model.layers.0.")
    })
    save_file(weights, path / "model.safetensors")
    destination = path.parent / f"v2-{request.param}"
    _worker(request.param, path, "cpu", destination)
    return destination


def reference_v2(model, ids, limit=0.08):
    """Compute full-prefix logits with explicit masks, rotary and clipped expert projections."""
    x = model.model.token_embedding(ids)
    positions = torch.arange(ids.shape[-1], device=ids.device)
    dist = positions[:, None] - positions[None, :]
    phase = positions[:, None].float() / 1000000 ** (torch.arange(0, 16, 2, device=ids.device).float() / 16)
    phase = torch.cat((phase, phase), -1)

    def local_position(tensor):
        left, right = tensor.chunk(2, -1)
        return tensor * phase.cos().to(x.dtype) + torch.cat((-right, left), -1) * phase.sin().to(x.dtype)

    for i, (layer, window) in enumerate(zip(model.model.layers, (None, 3, 7), strict=True)):
        norm = layer.input_layernorm(x)
        attn = layer.self_attn
        q, k, v = [proj(norm).unflatten(-1, (-1, 16)).transpose(1, 2)
                   for proj in (attn.q, attn.k, attn.v)]
        q, k = attn.q_norm(q), attn.k_norm(k)
        mask = dist >= 0
        if window is not None:
            mask = mask & (dist < window)
            q, k = local_position(q), local_position(k)
        context = F.scaled_dot_product_attention(q, k.repeat_interleave(2, dim=1),
                                                v.repeat_interleave(2, dim=1), attn_mask=mask)
        x = x + attn.out(context.transpose(1, 2).flatten(2))
        hidden = layer.post_attn_layernorm(x)
        if i != 1:
            x = x + layer.mlp(hidden)
            continue

        def expert_output(expert, states):
            gate, up = expert.gate(states), expert.up(states)
            gate = torch.where(gate > limit, limit, gate)
            up = torch.where(up > limit, limit, torch.where(up < -limit, -limit, up))
            return expert.down(F.silu(gate) * up)

        mlp = layer.mlp
        tokens = hidden.flatten(0, 1)
        scores = F.linear(tokens.float(), mlp.router.weight.float()).sigmoid()
        chosen = (scores + mlp.router.e_score_correction_bias).topk(2).indices
        weights = scores.gather(1, chosen)
        weights = 2.5 * weights / weights.sum(dim=-1, keepdim=True)
        routed = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(mlp.experts):
            rows, ranks = (chosen == expert_id).nonzero(as_tuple=True)
            if rows.numel():
                outputs = expert_output(expert, tokens.index_select(0, rows))
                routed.index_add_(0, rows, (outputs * weights[rows, ranks, None]).to(tokens.dtype))
        x = x + (routed.reshape_as(hidden) + expert_output(mlp.shared_experts, hidden))
    return model.lm_head(model.model.norm(x))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_exaone_v2_layer_windows_and_clipping(packed_v2, tmp_path, device):
    destination = tmp_path / "outputs"
    _worker("standalone", packed_v2, device, destination)
    model = load_checkpoint(packed_v2, device=device, dtype=torch.float16)
    ids = torch.tensor([[1] + [(7 * i + 13) % 95 for i in range(37)]], device=device)
    expected = reference_v2(model, ids).float().cpu()
    assert model.layer_windows == (None, 3, 7)
    assert (expected - reference_v2(model, ids, limit=float("inf")).float().cpu()).abs().max() > 1e-3
    for actual in load_file(destination.with_suffix(".safetensors")).values():
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)
    for key, tokens in json.loads(destination.read_text()).items():
        prompt = torch.tensor([_PROMPTS[key]], device=device)
        for token in tokens:
            next_id = reference_v2(model, prompt)[:, -1].argmax(-1, keepdim=True)
            assert next_id.item() == token
            prompt = torch.cat((prompt, next_id), dim=1)
        assert len(tokens) == _NEW_TOKENS


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"swiglu_limits": [0, -7]}, "nonnegative SwiGLU limit"),
        ({"sliding_windows": [0, 7]}, "must agree with sliding_windows"),
    ],
)
def test_exaone_moe_rejects_unimplemented_layer_settings(source, tmp_path, overrides, error):
    path = tmp_path / "source"
    copytree(source[1], path)
    settings = path / "config.json"
    settings.write_text(json.dumps({**json.loads(settings.read_text()), **overrides}))
    packed = tmp_path / "packed"
    with pytest.raises(ValueError, match=error):
        quantize_checkpoint(path, packed, group_size=32)
    assert not packed.exists()
