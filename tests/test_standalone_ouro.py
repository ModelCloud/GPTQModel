# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ouro packing, tokenwise exits and paged recurrent cache parity."""

import json

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_ouro_local_port import tiny_model
from tests.test_standalone_beam import unpack_weights


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def ouro_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    source = tmp_path_factory.mktemp("ouro-checkpoint")
    reference = tiny_model(
        total_ut_steps=3, use_sliding_window=True, sliding_window=4, max_window_layers=1,
        early_exit_threshold=None, attn_implementation="sdpa",
    )
    dense = reference.state_dict()
    (source / "config.json").write_text(json.dumps(reference.config.to_dict() | {
        "architectures": ["OuroForCausalLM"], "auto_map": {"AutoModel": "unavailable.Model"},
    }))
    save_file(dense, source / "model.safetensors")
    packed = source / "packed"
    kind = request.param
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=kind)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 14
    for name in ("model.early_exit_gate.weight", "model.early_exit_gate.bias", "model.norm.weight"):
        assert torch.equal(tensors[name], dense[name])
    reference.load_state_dict(unpack_weights(tensors, kind, 16, torch.float32), strict=True)
    return packed, reference


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_recurrent_slots_and_tokenwise_exit_parity(ouro_checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    packed, reference = ouro_checkpoint
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    reference.to(device)
    ids = [4, 6, 9, 11, 5, 8, 10, 7, 4, 9, 5]
    prompt = torch.tensor([ids], device=device)
    for options in ({}, {"exit_at_step": 0, "exit_threshold": 0.6}, {"exit_threshold": 0.7},
                    {"use_weighted_exit": True}, {"use_weighted_exit": True, "exit_at_step": 999}):
        expected = reference(prompt, use_cache=False, **options).logits
        before = model(prompt[:, :-3], use_cache=True, **options)
        after = model(prompt[:, -3:], cache=before.cache, use_cache=True, **options)
        torch.testing.assert_close(before.logits, expected[:, :-3], atol=8e-5, rtol=8e-5)
        torch.testing.assert_close(after.logits, expected[:, -3:], atol=8e-5, rtol=8e-5)
        assert tuple(pair[0].size(2) for pair in after.cache.layers.values()) == (11, 3) * 3

    scheduler = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    scheduler.submit("warm", ids[:-2], max_new_tokens=1)
    while not scheduler.step():
        pass
    assert scheduler._prefix
    expected = {}
    for request, tokens in enumerate((ids, ids[:-2])):
        scheduler.submit(request, tokens, max_new_tokens=4)
        sample = torch.tensor([tokens], device=device)
        expected[request] = []
        for _ in range(4):
            choice = reference(sample, use_cache=False).logits[:, -1:].argmax(-1)
            expected[request].append(choice.item())
            sample = torch.cat((sample, choice), dim=1)
    actual = {request: [] for request in expected}
    for _ in range(len(ids) + 3):
        for request, token, done in scheduler.step():
            actual[request].append(token)
            assert done == (len(actual[request]) == 4)
    assert actual == expected
