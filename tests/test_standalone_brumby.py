# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed degree-2 Brumby checkpoint and request-state regressions."""

import json
from functools import partial
from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
from gptqmodel_torch.brumby import StandaloneBrumby
from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf


@pytest.mark.parametrize(("mode", "format"), [
    ("compressed", "gemm"),
    ("paged", "gptq_v2"),
    ("exponential", "gemm"),
    ("calibrated", "gptq_v2"),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_packed_brumby_prefill_continuation_and_dispatch(tmp_path, monkeypatch, mode, format, device):
    from gptqmodel.models.ports.brumby.modeling_brumby import BrumbyForCausalLM
    from tests.test_brumby_local_port import tiny_config
    from tests.test_standalone_beam import unpack_weights

    settings = {"chunk_size": None if mode == "paged" else 3, "eos_token_id": None}
    if mode == "exponential":
        settings.update(use_exp=True, use_sliding_window=True, sliding_window=3, max_window_layers=1)

    config = tiny_config(**settings)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(521)
        reference = BrumbyForCausalLM(config).eval()
    source = tmp_path / "source"
    source.mkdir()
    config.save(source)
    original = reference.state_dict()
    save_file(original, source / "model.safetensors")

    options = {}
    if mode == "calibrated":
        options = {"calibration_data": [[1, 3, 4, 5, 6, 7], [3, 6, 9, 12, 15, 18]], "desc_act": True}
    packed = tmp_path / "packed"
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=format, **options)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 14
    for name, tensor in tensors.items():
        if name.endswith("g_proj.weight"):
            torch.testing.assert_close(tensor, original[name], atol=0, rtol=0)
    reference.load_state_dict(unpack_weights(tensors, format, 16, torch.float32), strict=True)
    legacy_rotary = "model.rotary_emb.inv_freq"
    if mode == "compressed":
        # The published packed model persists this otherwise derived buffer.
        staged = tmp_path / "published.safetensors"
        frequencies = reference.model.rotary_emb.inv_freq.clone()
        save_file({**tensors, legacy_rotary: frequencies}, staged)
        staged.replace(packed / "model.safetensors")
    reference.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)

    ids = torch.tensor([[0, 1, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]], device=device)
    mask = ids.ne(0).long()
    expected = reference(ids, attention_mask=mask, use_cache=False).logits
    independent = model(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(independent, expected, atol=8e-6, rtol=7e-5)
    prefill = model(ids[:, :2], attention_mask=mask[:, :2], use_cache=True)
    assert prefill.cache.get_seq_length() == 2
    append = model(ids[:, 2:5], attention_mask=mask[:, :5], cache=prefill.cache, use_cache=True)
    assert append.cache.get_seq_length() == 5
    last = model(ids[:, 5:], attention_mask=mask, cache=append.cache, use_cache=True)
    assert last.cache.get_seq_length() == ids.size(1)
    if mode in ("compressed", "calibrated"):
        for slot in ("keys", "values", "gates", "valid"):
            tail = last.cache.get_recurrent_state((0, slot))
            assert tail.untyped_storage().nbytes() == tail.nbytes
    torch.testing.assert_close(torch.cat((prefill.logits, append.logits, last.logits), dim=1), expected, atol=8e-6, rtol=7e-5)

    def greedy(prompt):
        out = reference(prompt, use_cache=True)
        tokens = []
        for _ in range(3):
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens.append(token.item())
            out = reference(token, cache=out.cache, use_cache=True)
        return tokens

    a = torch.tensor([[9, 10, 3, 4, 11, 12]], device=device)
    b = torch.tensor([[9, 10, 5, 6]], device=device)
    expected = {"a": greedy(a), "b": greedy(b)}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    engine.submit("warm", a[0].tolist(), max_new_tokens=1)
    for _ in range(a.size(1)):
        engine.step()
    assert len(engine._prefix) == (1 if mode in ("compressed", "calibrated") else 3)
    engine.submit("a", a[0].tolist(), max_new_tokens=3)
    engine.submit("b", b[0].tolist(), max_new_tokens=3)
    result = {key: [] for key in expected}
    for _ in range(a.size(1) + 3):
        for key, token, done in engine.step():
            result[key].append(token)
            assert done == (len(result[key]) == 3)
    assert result == expected

    if mode == "compressed":
        cache = model(a[:, :2], use_cache=True).cache

        def fail(hidden):
            raise RuntimeError("injected LM-head failure")

        with monkeypatch.context() as inject:
            inject.setattr(model.lm_head, "forward", fail)
            with pytest.raises(RuntimeError, match="injected LM-head failure"):
                model(a[:, 2:], cache=cache, use_cache=True)
        assert cache.get_seq_length() == 2
        resumed = model(a[:, 2:], cache=cache, use_cache=True)
        torch.testing.assert_close(resumed.logits, model(a).logits[:, 2:], atol=8e-6, rtol=7e-5)
        save_file({**tensors, legacy_rotary: frequencies * 2}, staged)
        staged.replace(packed / "model.safetensors")
        with pytest.raises(ValueError, match="configured Brumby rotary frequencies"):
            load_checkpoint(packed, device=device, dtype=torch.float32)


def test_brumby_release_projection_inventory():
    config = {
        "model_type": "brumby",
        "architectures": ["BrumbyForCausalLM"],
        "rope_theta": 1000000,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneBrumby(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == 483
    assert len(projections) == 280
    assert all(not name.endswith("g_proj.weight") for name in projections)
    released = {default_checkpoint_leaf(default_checkpoint_attn_key(name)): shape for name, shape in shapes.items()}
    digest = sha256(json.dumps(sorted(released.items()), separators=(",", ":")).encode()).hexdigest()
    assert digest == "b97bf50cfad38b6fbd2cbdc4e94b3f9ae8d4327956e1a2352c7e0b1be331cb37"


def test_brumby_large_vocab_budget_is_scoped(tmp_path, monkeypatch):
    from datashoal.safetensors import TensorLimits

    from gptqmodel_torch import checkpoint

    # An explicit limit disables the generic per-tensor allowance, isolating Brumby's exception.
    limits = TensorLimits(max_materialized_bytes=16)
    monkeypatch.setattr(checkpoint, "CheckpointIndex", partial(checkpoint.CheckpointIndex, limits=limits))
    monkeypatch.setattr(checkpoint, "_BRUMBY_RELEASE_VOCAB_SHAPE", (4, 4))
    weights = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    names = ("model.embed_tokens.weight", "lm_head.weight")
    save_file({name: weights + number for number, name in enumerate((*names, "other"))}, tmp_path / "model.safetensors")
    index = checkpoint._checkpoint_index(tmp_path, model_type="brumby")
    reader = ((ref.name, tensor) for ref, tensor in index.load(granularity="tensor", zero_copy=False))
    assert {name for name, _ in (next(reader), next(reader))} == set(names)
    with pytest.raises(ValueError, match="max_materialized_bytes"):
        next(reader)
