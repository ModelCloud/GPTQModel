# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Zamba2 memory owners, adapters, and request-local hybrid state."""

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


def _config(memories, rotary):
    from gptqmodel.models.ports.native.zamba2.configuration_zamba2 import Zamba2Config

    return Zamba2Config(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, layers_block_type=["mamba"] + ["hybrid"] * 4,
        mamba_d_conv=4, mamba_d_state=8, mamba_expand=2, n_mamba_heads=8, mamba_ngroups=2, chunk_size=8,
        num_mem_blocks=memories, use_shared_attention_adapter=rotary, use_mem_rope=rotary, adapter_rank=8,
        max_position_embeddings=128,
    )


@pytest.fixture(scope="module", params=[(1, True), (2, False)], ids=["one-rope-adapted", "two-norope"])
def packed_zamba2(request, tmp_path_factory):
    from gptqmodel.models.ports.native.zamba2.modeling_zamba2 import Zamba2ForCausalLM

    config = _config(*request.param)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(743)
        model = Zamba2ForCausalLM(config).eval().half()
        for name, value in model.named_parameters():
            if "adapter_list" in name:
                value.normal_(0.0, 0.13)
    root = tmp_path_factory.mktemp("zamba2")
    dense = root / "dense"
    model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")), save_original_format=False)
    options = json.loads((dense / "config.json").read_text())
    options["auto_map"] = {"AutoModelForCausalLM": "never.Import"}
    (dense / "config.json").write_text(json.dumps(options))
    (dense / "never.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    packed = {}
    for format_ in ("convert", "convert_gptq_v2"):
        output = root / format_
        _worker(f"sharded_{format_}", dense, "cpu", output)
        packed[format_] = output
    return dense, packed, request.param


@pytest.mark.parametrize("format_", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_zamba2_shared_memory_and_paged_continuation(packed_zamba2, format_, device):
    from gptqmodel.models.ports.native.zamba2.modeling_zamba2 import Zamba2ForCausalLM
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.dispatch import _BatchCache
    from gptqmodel_torch.gptq import GPTQLinear
    from gptqmodel_torch.llama import _AWQLinear

    dense, paths, (memories, _) = packed_zamba2
    model = load_checkpoint(paths[format_], device=device)
    oracle = Zamba2ForCausalLM.load(
        dense, dtype=torch.float16, attn_implementation="sdpa", use_kernels=False,
    ).to(device).eval()
    for name, block in model.named_modules():
        if isinstance(block, (_AWQLinear, GPTQLinear)):
            identity = torch.eye(block.in_features, device=device, dtype=model.dtype)
            oracle.get_submodule(name).weight.copy_(block(identity).T)

    assert model.model.token_embedding.weight is model.lm_head.weight
    owners = tuple(i for i, layer in enumerate(model.model.layers) if hasattr(layer, "shared_transformer"))
    assert owners == tuple(range(1, memories + 1))
    for slot, owner in enumerate(owners):
        memory = model.model.layers[owner].shared_transformer
        assert list(memory.mlp.gate_up_proj_adapter_list) == [str(n) for n in range(slot, 4, memories)]

    prompt = [3, 7, 18, 8, 4]
    ids = torch.tensor([prompt], device=device)
    full = model(ids, use_cache=True)
    expected = oracle(ids, logits_to_keep=0, use_cache=False).logits
    torch.testing.assert_close(full.logits, expected, rtol=3e-3, atol=1e-3)
    start = model(ids[:, :2], use_cache=True)
    cut = model(ids[:, 2:], cache=start.cache, use_cache=True)
    torch.testing.assert_close(cut.logits, full.logits[:, 2:], rtol=3e-3, atol=1e-3)
    assert set(cut.cache.layers) == {1, 2, 3, 4}
    assert set(cut.cache.recurrent) == set(cut.cache.convolution) == set(range(5))
    assert not torch.equal(cut.cache.layers[1][0], cut.cache.layers[1 + memories][0])

    prompts = {"first": prompt, "second": [*prompt[:-1], 17]}
    output = {key: [] for key in prompts}
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    for step in range(12):
        if step in (0, 2):
            name = "first" if step == 0 else "second"
            dispatch.submit(name, prompts[name], max_new_tokens=3)
        for name, token, _ in dispatch.step():
            output[name].append(token)
    assert all(len(tokens) == 3 for tokens in output.values())
    for name, prefix in prompts.items():
        for token in output[name]:
            assert model(torch.tensor([prefix], device=device)).logits[0, -1].argmax().item() == token
            prefix = [*prefix, token]

    probe = [*prompt[:-1], 15]
    dispatch.submit("reuse", probe, max_new_tokens=2)
    dispatch.step()
    request = dispatch._active["reuse"]
    assert request.position == len(probe)
    batch = _BatchCache([request], 2, len(model.model.layers))
    append = model(torch.tensor([probe], device=device), use_cache=True).cache
    for layer in range(5):
        torch.testing.assert_close(batch.get_conv_state(layer), append.get_conv_state(layer), rtol=3e-3, atol=1e-3)
        torch.testing.assert_close(batch.get_recurrent_state(layer), append.get_recurrent_state(layer), rtol=3e-3, atol=1e-3)
    for layer in append.layers:
        torch.testing.assert_close(batch.layers[layer].keys, append.layers[layer][0], rtol=3e-3, atol=2e-3)
        torch.testing.assert_close(batch.layers[layer].values, append.layers[layer][1], rtol=3e-3, atol=2e-3)


@pytest.mark.parametrize(("width", "layers", "state", "heads", "hybrids", "memory", "rotary", "count", "digest"), [
    (2048, 38, 128, 64, (5, 11, 17, 23, 29, 35), 1, True, 406,
     "7e01363e4772c395e7e1b0111ab6d192177a5b665cd2c825c020a0a343c9111f"),
    (2560, 54, 64, 80, (6, 12, 18, 24, 30, 36, 42, 47, 51), 2, False, 531,
     "691a851cc3a48c8fc06f468914418aa21eea5dfe72efd96b5ed40a9be427ae29"),
])
def test_released_zamba2_headers(width, layers, state, heads, hybrids, memory, rotary, count, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    cfg = {
        "model_type": "zamba2", "architectures": ["Zamba2ForCausalLM"], "vocab_size": 32000,
        "hidden_size": width, "num_hidden_layers": layers,
        "layers_block_type": ["hybrid" if i in hybrids else "mamba" for i in range(layers)],
        "num_mem_blocks": memory, "n_mamba_heads": heads, "mamba_d_state": state,
        "use_mem_rope": rotary, "use_shared_attention_adapter": rotary,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(cfg)(cfg)
    shapes, projections = _source_shapes(model)
    del shapes["lm_head.weight"]
    assert len(shapes) == count and len(projections) == 2 * layers + len(hybrids)
    # The recorded headers use the released spellings. Translate only
    # known module segments and keep the published digests independent.
    aliases = {
        "token_embedding": "embed_tokens",
        "q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj",
        "mlp": "feed_forward", "fused_gate_up": "gate_up_proj", "down": "down_proj",
    }
    shapes = {
        ".".join(aliases.get(part, part) for part in name.split(".")): shape
        for name, shape in shapes.items()
    }
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
