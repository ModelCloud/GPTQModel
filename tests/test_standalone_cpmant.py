# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise CPM-Ant release names, packed projections and its learned prompt cache."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["gemm", "gptq_v2"])
def cpmant_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import CpmAntConfig, CpmAntForCausalLM

    config = CpmAntConfig(
        hidden_size=32, dim_ff=64, dim_head=8, num_attention_heads=4, num_hidden_layers=2,
        vocab_size=64, prompt_length=3, prompt_types=3, segment_types=4,
        position_bias_num_buckets=8, position_bias_max_distance=32,
        tie_word_embeddings=request.param == "gptq_v2",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(641)
        reference = CpmAntForCausalLM(config).eval()
    root = tmp_path_factory.mktemp("cpmant-checkpoint")
    source = root / "source"
    source.mkdir()
    legacy = request.param == "gemm"
    dense = reference.state_dict()
    if not legacy:
        dense.pop("lm_head.weight")
    if legacy:
        dense = {k.removeprefix("cpmant."): v for k, v in dense.items()}
    payload = config.to_dict()
    payload.update(architectures=["CPMAntForCausalLM" if legacy else "CpmAntForCausalLM"],
                   auto_map={"AutoModelForCausalLM": "missing.Model"})
    (source / "config.json").write_text(json.dumps(payload))
    save_file(dense, source / "model.safetensors")
    mode = "convert" if legacy else "convert_gptq_v2"
    packed = root / "packed"
    _worker(f"sharded_{mode}", source, "cpu", packed)
    assert (packed / "model.safetensors.index.json").is_file()
    return source, packed, config, request.param


def _reference(weights, config, kind, device):
    from transformers import CpmAntForCausalLM

    from gptqmodel_torch.awq import dequantize_gemm
    from gptqmodel_torch.gptq import _unpack_last

    dense = {k: v for k, v in weights.items() if not k.endswith((".qweight", ".qzeros", ".scales", ".g_idx"))}
    for name, codes in weights.items():
        if not name.endswith(".qweight"):
            continue
        path = name.removesuffix(".qweight")
        scales, zeros = weights[path + ".scales"].float(), weights[path + ".qzeros"]
        if kind == "gemm":
            recovered = dequantize_gemm(codes, zeros, scales, 4, 32)
        else:
            shifts = torch.arange(0, 32, 4, dtype=torch.int32)
            codes = ((codes[:, None] >> shifts[None, :, None]) & 15).flatten(0, 1)
            groups = weights[path + ".g_idx"].long()
            recovered = (codes - _unpack_last(zeros)[groups]) * scales[groups]
        dense[path + ".weight"] = recovered.T.contiguous()
    if "lm_head.weight" not in dense:
        dense["lm_head.weight"] = dense["cpmant.input_embedding.weight"][:config.vocab_size]
    reference = CpmAntForCausalLM(config).eval()
    dense = {
        key.replace(".relative_attn_bias", ".relative_attention_bias").replace(".self_attn.attn.q.", ".self_att.self_attention.project_q.")
        .replace(".self_attn.attn.k.", ".self_att.self_attention.project_k.")
        .replace(".self_attn.attn.v.", ".self_att.self_attention.project_v.")
        .replace(".self_attn.attn.out.", ".self_att.self_attention.attention_out.")
        .replace(".self_attn.attn.", ".self_att.self_attention.")
        .replace(".self_attn.", ".self_att.").replace(".layernorm_before_attn.", ".layernorm_before_attention.")
        .replace(".mlp.", ".ffn."): value
        for key, value in dense.items()
    }
    reference.load_state_dict(dense)
    return reference.to(device)


def _generate(model, prompt, count, device):
    tokens = torch.tensor([prompt], device=device)
    cache, result = None, []
    for _ in range(count):
        output = model(tokens, cache=cache, use_cache=True)
        cache = output.cache
        choice = output.logits[:, -1:].argmax(-1)
        tokens = torch.cat((tokens, choice), dim=1)
        result.append(choice.item())
    return result


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable",
))])
@torch.inference_mode()
def test_cpmant_packed_prompt_relative_bias_and_dispatch(cpmant_checkpoint, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    source, packed, config, kind = cpmant_checkpoint
    model = load_checkpoint(packed, device=device)
    tensors = dict(checkpoint_tensors(packed))
    reference = _reference(tensors, config, kind, device)
    assert sum(name.endswith(".qweight") for name in tensors) == 14
    for key, tensor in checkpoint_tensors(source):
        target = key if key.startswith(("cpmant.", "lm_head.")) else "cpmant." + key
        if target in tensors:
            assert torch.equal(tensors[target], tensor)
    assert (model.lm_head is None) == (kind == "gptq_v2")

    ids = torch.tensor([[0, 0, 3, 5, 7, 9, 11], [0, 2, 3, 5, 7, 9, 13]], device=device)
    first = model(ids[:, :-1], use_cache=True)
    expected = reference(ids[:, :-1], use_cache=True)
    torch.testing.assert_close(first.logits, expected.logits, atol=8e-5, rtol=2e-5)
    assert first.cache.get_seq_length() == ids.size(1) - 1 + config.prompt_length
    with pytest.raises(ValueError, match="complete CPM-Ant token prefix"):
        model(ids[:, -1:], cache=first.cache)
    cached = model(ids, cache=first.cache)
    expected = reference(ids, cache=expected.cache)
    torch.testing.assert_close(cached.logits, expected.logits, atol=8e-5, rtol=2e-5)

    prompts = {"left": [0, 3, 5, 7, 11], "right": [0, 3, 5, 7, 13], "short": [5, 3, 7]}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=16)), batching=BatchingConfig(max_batch_size=3))
    for name in ("left", "right"):
        engine.submit(name, prompts[name], max_new_tokens=3)
    events = engine.step()
    for ident, row in engine._active.items():
        single = model(torch.tensor([prompts[ident]], device=device), use_cache=True)
        assert len(row.pages) == 4
        for layer, (keys, values) in single.cache.layers.items():
            for slot, tensor in enumerate((keys, values)):
                paged = torch.cat([page.layers[layer, slot] for page in row.pages], dim=1)
                torch.testing.assert_close(paged, tensor[0], atol=2e-5, rtol=2e-5)
    engine.submit("short", prompts["short"], max_new_tokens=3)
    for _ in range(5):
        events.extend(engine.step())
    actual = defaultdict(list)
    for ident, token, _ in events:
        actual[ident].append(token)
    assert dict(actual) == {name: _generate(reference, prompt, 3, device) for name, prompt in prompts.items()}
    assert not engine._prefix


def test_cpmant_release_geometry_and_missing_head_policy():
    from types import SimpleNamespace

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_inspection import resolve_config
    from gptqmodel_torch.cpmant import StandaloneCpmAnt

    config = resolve_config({"architectures": ["CPMAntForCausalLM"]}).config
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = StandaloneCpmAnt.from_dense_index(config, SimpleNamespace(refs={"lm_head.weight": None}))
    shapes, packed = _source_shapes(model)
    assert len(shapes) == 437 and len(packed) == 336
    # Recover the historical names used by the pinned shape inventory.
    inventory = {}
    for key, shape in shapes.items():
        key = key.removeprefix("cpmant.").replace(".relative_attn_bias", ".relative_attention_bias")
        key = key.replace(".self_attn.attn.", ".self_attn.attention.")
        inventory[key.replace(".layernorm_before_attn.", ".layernorm_before_attention.")] = shape
    data = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(data).hexdigest() == "918bc54381eb5419b304f5d096f2d1cb888d9f151ddd7cec6d6345d4997bdb64"
    with pytest.raises(ValueError, match="Missing CPM-Ant lm_head.weight"):
        StandaloneCpmAnt.from_packed_index(config, SimpleNamespace(refs={}))
