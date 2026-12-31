# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LongLLaMA packed checkpoints and request-local focused attention memory."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig


_DEVICES = [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


@pytest.fixture(scope="module", params=[
    ("gemm", True, False), ("gptq_v2", False, True),
], ids=["awq-relative-rope", "gptq-v2-unrotated-memory"])
def checkpoint(tmp_path_factory, request):
    from datashoal import SafeTensors as st

    from gptqmodel.models.ports.llama.configuration_longllama import LongLlamaConfig
    from gptqmodel.models.ports.llama.modeling_longllama import LongLlamaForCausalLM
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from tests.test_llama_local_port import save_tokenizer

    fmt, positional, sdpa = request.param
    root = tmp_path_factory.mktemp("longllama")
    config = LongLlamaConfig(
        num_hidden_layers=2, hidden_size=32, intermediate_size=64, vocab_size=64, num_attention_heads=4,
        max_position_embeddings=4, last_context_length=2, mem_layers=[1], mem_dtype="bfloat16",
        mem_positionals=positional, mem_attention_grouping=(2, 2), torch_attention=sdpa,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1771)
        dense = LongLlamaForCausalLM(config).eval()
    source = root / "source"
    source.mkdir()
    raw = config.to_dict()
    raw.update(architectures=["LongLlamaForCausalLM"], auto_map={"AutoModelForCausalLM": "omitted.VendorCode"})
    (source / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    st.save(source / "model.safetensors", dense.state_dict())
    save_tokenizer(source)
    return quantize_checkpoint(source, root / "packed", group_size=16, checkpoint_format=fmt)


def _check_cache(got, oracle):
    assert got.get_local_length() == oracle.get_local_length()
    assert got.get_seq_length() == oracle.get_seq_length()
    for layer, ref in zip(got.layers, oracle.layers, strict=True):
        torch.testing.assert_close(layer.keys.float(), ref.keys.float(), atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(layer.values.float(), ref.values.float(), atol=2e-3, rtol=2e-3)
        if layer.memory:
            assert ref.memory is not None
            assert all(page.keys.dtype == torch.bfloat16 for page in layer.memory)
            keys = torch.cat([page.keys for page in layer.memory], dim=-2)
            values = torch.cat([page.values for page in layer.memory], dim=-2)
            valid = torch.cat([page.valid for page in layer.memory], dim=-1)
            torch.testing.assert_close(keys.float(), ref.memory.keys.float(), atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(values.float(), ref.memory.values.float(), atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(valid, ref.memory.masks[:, 0, :, 0].eq(0))
        else:
            assert ref.memory is None


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_longllama_packed_prefill_and_local_flush(checkpoint, device):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(checkpoint, device=device, dtype=torch.float16)
    reference = GPTQModel.load(str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16)).model
    ids = torch.tensor([[0, 0, 3, 7, 11, 5, 3, 8, 15, 7, 11], [0, 0, 0, 5, 6, 8, 9, 4, 10, 17, 22]], device=device)
    mask = ids.ne(0)
    initial = model(ids, attention_mask=mask, use_cache=True)
    expected = reference(ids, attention_mask=mask, use_cache=True)
    torch.testing.assert_close(initial.logits[mask], expected.logits[mask], atol=2e-3, rtol=2e-3)
    assert initial.cache.geometry == (2, (4, 4, 1))
    _check_cache(initial.cache, expected.cache)
    limited = model(ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
    torch.testing.assert_close(limited.logits, initial.logits[:, -1:], atol=2e-3, rtol=2e-3)
    assert limited.cache.geometry == initial.cache.geometry

    tail = torch.tensor([[5, 12, 3, 7], [8, 4, 6, 9]], device=device)
    mask = torch.cat((mask, torch.ones_like(tail).bool()), dim=-1)
    with pytest.raises(ValueError, match="must cover"):
        model(tail, attention_mask=mask[:, :2], cache=initial.cache, use_cache=True)
    observed = model(tail, attention_mask=mask, cache=initial.cache, use_cache=True)
    expected = reference(tail, attention_mask=mask, cache=expected.cache, use_cache=True)
    torch.testing.assert_close(observed.logits, expected.logits, atol=2e-3, rtol=2e-3)
    assert torch.equal(observed.logits.argmax(-1), expected.logits.argmax(-1))
    assert observed.cache.geometry == (2, (4, 4, 1, 4))
    _check_cache(observed.cache, expected.cache)
    assert observed.cache.layers[1].memory[0] is initial.cache.layers[1].memory[0]
    assert initial.cache.geometry == (2, (4, 4, 1))
    retry = model(tail, attention_mask=mask, cache=initial.cache, use_cache=True)
    torch.testing.assert_close(retry.logits, observed.logits, atol=0, rtol=0)


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_longllama_dispatch_cohorts_preserve_each_window_partition(checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(checkpoint, device=device, dtype=torch.float16)
    prompts = {0: [3, 7, 11, 13, 19], 1: [3, 7, 11, 13, 19, 23], 2: [5, 7, 9, 12, 20]}
    expected = {}
    for ident, raw in prompts.items():
        ids = torch.tensor([raw], device=device)
        out = model(ids, use_cache=True)
        expected[ident] = []
        for _ in range(6):
            token = out.logits[:, -1:].argmax(-1)
            expected[ident].append(token.item())
            out = model(token, cache=out.cache, use_cache=True)

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather"), batching=BatchingConfig(max_batch_size=3))
    actual = defaultdict(list)

    def step():
        for ident, token, _ in engine.step():
            actual[ident].append(token)

    for ident in (0, 2):
        engine.submit(ident, prompts[ident], max_new_tokens=6)
    step()
    first_page = engine._active[0].model_state["longllama"].layers[1].memory[0]
    engine.submit(1, prompts[1], max_new_tokens=6)
    step()
    req0, req1 = (engine._active[i] for i in (0, 1))
    assert req0.position == req1.position
    assert req0.model_state["longllama"].geometry == (3, (3,))
    assert req1.model_state["longllama"].geometry == (2, (4,))
    assert req0.model_state["longllama"].layers[1].memory[0] is first_page
    assert req1.model_state["longllama"].layers[1].memory[0] is not first_page
    for _ in range(6):
        if not engine._active:
            break
        step()
    assert not engine._active
    assert actual == expected
    assert not engine._prefix


def test_longllama_released_safetensors_inventory():
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf
    from gptqmodel_torch.longllama import StandaloneLongLlama

    config = {
        "model_type": "longllama", "vocab_size": 32000, "hidden_size": 3200, "intermediate_size": 8640,
        "num_hidden_layers": 26, "num_attention_heads": 32, "max_position_embeddings": 2048,
        "mem_layers": [6, 12, 18], "mem_dtype": "bfloat16",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64},
    }
    with torch.device("meta"):
        model = StandaloneLongLlama(config)
    shapes, packed = _source_shapes(model)
    assert len(shapes) == 263 and len(packed) == 182
    released = {default_checkpoint_leaf(default_checkpoint_attn_key(name)): shape for name, shape in shapes.items()}
    assert len(released) == len(shapes)
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "b53f67a90f78cd85bd4af52fd6339fb276cdbd5c162b6f3fa0a0ae22d6e9f610"
