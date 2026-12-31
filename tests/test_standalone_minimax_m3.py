# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Test MiniMax M3 release extraction, indexed attention, and paged prefix reuse."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors
from safetensors.torch import load_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies


_PROMPTS = [[3, 7, 11, 14, 9, 8, 2, 40, 9, 6, 5, 27], [3, 7, 11, 14, 9, 8, 2, 40, 5, 6, 7, 3, 2], [12, 6, 3, 5, 19]]
_PREFILL = [3 + (9 * i) % 90 for i in range(29)]


def _reference(config):
    from gptqmodel.models.ports.native.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLTextConfig
    from gptqmodel.models.ports.native.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLForCausalLM

    config = MiniMaxM3VLTextConfig(**config)
    config._attn_implementation = "eager"
    return MiniMaxM3VLForCausalLM(config).eval()


def _release_names(key):
    if ".experts." in key:
        for new, old in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            key = key.replace("." + new + ".", "." + old + ".")
    key = key.replace(".mlp.gate.e_score_correction_bias", ".mlp.e_score_correction_bias")
    if any(f".mlp.{part}" in key for part in ("experts.", "shared_experts.", "gate.", "e_score_correction_bias")):
        key = key.replace(".mlp.", ".block_sparse_moe.")
    return "language_model." + key.replace(".self_attn.indexer.", ".self_attn.index_")


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    config = {
        "hidden_size": 64, "head_dim": 16, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 2, "vocab_size": 96, "rotary_dim": 8, "intermediate_size": 32,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "dense_intermediate_size": 64, "shared_intermediate_size": 32,
        "num_local_experts": 4, "num_experts_per_tok": 2, "moe_layer_freq": [0, 1],
        "architectures": ["MiniMaxM3SparseForCausalLM"],
        "sparse_attention_config": {
            "use_sparse_attention": True, "sparse_attention_freq": [0, 1], "sparse_disable_index_value": [0, 1],
            "sparse_num_index_heads": 2, "sparse_index_dim": 16, "sparse_block_size": 4, "sparse_topk_blocks": 2,
        },
    }
    torch.manual_seed(3241)
    model = _reference(config)
    with torch.no_grad():
        bias = model.model.layers[1].mlp.router.e_score_correction_bias
        bias.copy_(torch.tensor([0.02, 0.0, -0.04, 0.03]))
    weights = {"vision_tower.vision_model.embeddings.patch_embedding.weight": torch.ones(2, 2)}
    for name, weight in model.state_dict().items():
        if name.endswith(".experts.gate_up_proj"):
            for expert, fused in enumerate(weight):
                for proj, part in zip(("gate_proj", "up_proj"), fused.chunk(2, 0), strict=True):
                    weights[_release_names(f"{name.removesuffix('gate_up_proj')}{expert}.{proj}.weight")] = part.clone()
        elif name.endswith(".experts.down_proj"):
            for expert, part in enumerate(weight):
                weights[_release_names(f"{name.removesuffix('down_proj')}{expert}.down_proj.weight")] = part.clone()
        elif name.endswith(".gate_up_proj.weight"):
            for proj, part in zip(("gate_proj", "up_proj"), weight.chunk(2, 0), strict=True):
                weights[_release_names(name.replace("gate_up_proj", proj))] = part.clone()
        else:
            weights[_release_names(name)] = weight.contiguous()
    root = tmp_path_factory.mktemp("minimax-m3-release")
    release = {"model_type": "minimax_m3_vl", "text_config": config, "auto_map": {"AutoModel": "bad.Model"}}
    (root / "config.json").write_text(json.dumps(release), encoding="utf-8")
    SafeTensors.save(root / "model.safetensors", weights)
    return root, config


def _worker(*args):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_minimax_m3", *map(str, args)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=180,
    )


@pytest.fixture(scope="module", params=["gemm", "gptq_v2"], ids=["awq", "gptq-v2"])
def packed(source, request):
    root, config = source
    checkpoint = root / request.param
    _worker("convert", root, checkpoint, request.param)
    return checkpoint, config


def _unpack(packed, device):
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    raw = {name: value.to(device) for name, value in checkpoint_tensors(packed)}
    awq = packed.name == "gemm"
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28] if awq else list(range(0, 32, 4)), device=device)
    state = {k: v for k, v in raw.items() if k.endswith((".weight", ".e_score_correction_bias"))}
    for name in raw:
        if not name.endswith(".qweight"):
            continue
        prefix = name.removesuffix("qweight")
        words = raw[name].to(torch.int64)
        if awq:
            codes = ((words.unsqueeze(-1) >> shifts) & 15).flatten(1)
        else:
            codes = ((words.unsqueeze(1) >> shifts[None, :, None]) & 15).flatten(0, 1)
        zeros = ((raw[prefix + "qzeros"].long().unsqueeze(-1) >> shifts) & 15).flatten(1)
        if awq:
            groups = torch.arange(codes.size(0), device=device) // (codes.size(0) // zeros.size(0))
        else:
            groups = raw[prefix + "g_idx"].long()
        state[prefix + "weight"] = ((codes - zeros[groups]) * raw[prefix + "scales"][groups]).T.contiguous()
    return state


def _dense_reference(packed, config, device):
    model = _reference(config).to(device)
    _load_text_reference(model, _unpack(packed, device), config)
    return model


def _load_text_reference(model, state, config):
    reference = {}
    for key in model.state_dict():
        if key.endswith((".experts.gate_up_proj", ".experts.down", ".experts.down_proj")):
            prefix, _, leaf = key.rpartition(".")
            if leaf in ("down", "down_proj"):
                values = [state[f"{prefix}.{e}.down.weight"] for e in range(config["num_local_experts"])]
            else:
                values = [torch.cat((state[f"{prefix}.{e}.gate.weight"], state[f"{prefix}.{e}.up.weight"]))
                          for e in range(config["num_local_experts"])]
            reference[key] = torch.stack(values)
        elif key.endswith(".gate_up_proj.weight"):
            reference[key] = torch.cat((state[key.replace("gate_up_proj", "gate")],
                                        state[key.replace("gate_up_proj", "up")]))
        else:
            reference[key] = state[key]
    model.load_state_dict(reference, strict=True)


@torch.inference_mode()
def test_minimax_m3_expert_accepts_gated_mlp_activation_argument():
    from gptqmodel_torch.minimax_m3 import _MLPWithSwiGLU

    config = {"hidden_size": 2, "intermediate_size": 2, "swiglu_alpha": 1.5, "swiglu_limit": 2.0}
    expert = _MLPWithSwiGLU(config, group=None)
    for projection in (expert.gate, expert.up, expert.down):
        projection.weight.copy_(torch.eye(2))
    x = torch.tensor([[-3.0, 4.0], [0.5, -0.25]])
    gate = x.clamp(max=2.0)
    expected = (gate * (1.5 * gate).sigmoid()) * (x.clamp(-2.0, 2.0) + 1.0)
    torch.testing.assert_close(expert(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(expert(x, torch.square), x.square() * x, rtol=0, atol=0)
    torch.testing.assert_close(expert(x, activation=torch.square), x.square() * x, rtol=0, atol=0)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_minimax_m3_prefill_cache_and_dispatch(packed, tmp_path, device):
    checkpoint, config = packed
    outputs = tmp_path / "results.safetensors"
    _worker("load", checkpoint, outputs, device)
    actual = load_file(outputs)
    model = _dense_reference(checkpoint, config, device)
    ids = torch.tensor([_PREFILL], device=device)
    positions = 8192 + torch.arange(ids.size(1), device=device)[None]
    expected = model(ids, position_ids=positions, use_cache=False).logits.cpu()
    torch.testing.assert_close(actual["prefill"], expected, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(actual["cached"], expected[:, 17:], atol=3e-5, rtol=3e-4)
    for i, prompt in enumerate(_PROMPTS):
        tokens = torch.tensor([prompt], device=device)
        expected = []
        for _ in range(3):
            predicted = model(tokens, use_cache=False).logits[:, -1].argmax(dim=-1).reshape(1, 1)
            expected.append(predicted.item())
            tokens = torch.cat((tokens, predicted), dim=-1)
        assert actual[f"tokens{i}"].tolist() == expected


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_minimax_m3_index_ties_and_unfinished_block(device):
    from gptqmodel_torch.minimax_m3_attention import _select_blocks

    query = torch.zeros(1, 2, 3, 8, device=device)
    key = torch.zeros(1, 1, 13, 8, device=device)
    positions = torch.tensor([[2, 5, 12]], device=device)
    allowed = (torch.arange(13, device=device) <= positions[..., None])[:, None]
    result = _select_blocks(query, key, allowed, positions, block_size=4, topk=2, local=1)
    assert result.tolist() == [[[[0, 1], [1, 0], [3, 0]]] * 2]


def test_minimax_m3_released_text_manifest():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.minimax_m3 import StandaloneMiniMaxM3Text

    config = {
        "model_type": "minimax_m3_vl_text", "hidden_size": 6144, "vocab_size": 200064,
        "num_hidden_layers": 60, "intermediate_size": 3072, "rotary_dim": 64,
        "moe_layer_freq": [0] * 3 + [1] * 57,
        "sparse_attention_config": {"sparse_attention_freq": [0] * 3 + [1] * 57},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneMiniMaxM3Text(config)
    shapes, packable = _source_shapes(model)
    assert len(shapes) == 22893 and len(packable) == 22422
    external = {_release_names(name): shape for name, shape in shapes.items()}
    digest = hashlib.sha256(json.dumps(external, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "b508c6209e8eb3e9eb704d167e167208bafb0a26337823fa8e8de9509199b1bf"


@torch.inference_mode()
def _run(mode, source, destination, argument):
    _block_model_dependencies()
    if mode == "convert":
        from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_minimax_m3_text_checkpoint

        quantize_minimax_m3_text_checkpoint(src=source, dst=destination, group_size=32, checkpoint_format=argument)
        assert not any("vision_tower" in name for name, _ in checkpoint_tensors(destination))
        return
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(source, device=argument, dtype=torch.float32)
    ids = torch.tensor([_PREFILL], device=argument)
    positions = 8192 + torch.arange(ids.size(1), device=argument)[None]
    prefill = model(ids, position_ids=positions).logits
    start = model(ids[:, :17], position_ids=positions[:, :17], use_cache=True)
    cached = model(ids[:, 17:], position_ids=positions[:, 17:], cache=start.cache, use_cache=True).logits
    result = {"prefill": prefill.cpu(), "cached": cached.cpu()}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    engine.submit(0, _PROMPTS[0], max_new_tokens=3)
    tokens = [[], [], []]
    for _ in range(20):
        for req, token, _ in engine.step():
            tokens[req].append(token)
    assert len(engine._prefix) >= 2
    engine.submit(1, _PROMPTS[1], max_new_tokens=3)
    engine.submit(2, _PROMPTS[2], max_new_tokens=3)
    for _ in range(20):
        for req, token, _ in engine.step():
            tokens[req].append(token)
    for i, values in enumerate(tokens):
        result[f"tokens{i}"] = torch.tensor(values)
    SafeTensors.save(destination, result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    _run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
