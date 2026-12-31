# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from tests.test_nemotron_omni_local_port import legacy_state, tiny_model
from tests.test_standalone_nemotron_omni import _pack_omni, _samples


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]


@pytest.mark.parametrize("checkpoint_format", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
@eager_torch_ssm_kernels()
def test_nemotron_omni_packed_prepared_audio_and_mixed_dispatch(tmp_path, monkeypatch, checkpoint_format, device):
    reference = tiny_model(legacy_radio_layout=True, video_pruning_rate=0.7)
    reference.embed_audio.linear_2.weight.mul_(64)
    packed = _pack_omni(tmp_path, reference, legacy_state(reference), checkpoint_format)
    reference.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)

    features = torch.randn(3, 33, 16, generator=torch.Generator().manual_seed(2093)).to(device)
    mask = torch.arange(33, device=device)[None] < torch.tensor([[23], [24], [25]], device=device)
    audio_ids = torch.full((1, 11), 20, device=device)
    vision = _samples(device)
    cases = {}
    for key in ("text", "image", "video"):
        values = dict(vision[key])
        values["input_ids"] = torch.cat((values["input_ids"], audio_ids), dim=1)
        cases[key] = dict(values, input_features=features, input_features_mask=mask)
    cases["other-audio"] = dict(cases["text"], input_features=features.flip(1).neg())

    wanted, direct_logits, prefills = {}, {}, {}
    for key, row in cases.items():
        actual = model(**row, use_cache=True)
        expected = reference(**row, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=7e-5, rtol=3e-4)
        prefills[key] = actual.logits
        prefill = actual.logits[:, -1]
        first = prefill[:, None].argmax(-1)
        assert first.equal(expected.logits[:, -1:].argmax(-1))
        expected = reference(first, use_cache=True, cache=expected.cache)
        actual = model(first, cache=actual.cache, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=7e-5, rtol=3e-4)
        wanted[key] = [first.item(), actual.logits[:, -1:].argmax(-1).item()]
        direct_logits[key] = [prefill, actual.logits[:, -1]]
    assert (prefills["text"] - prefills["other-audio"]).abs().max() > 1e-5

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=4))
    seen = {key: [] for key in cases}
    for key, row in cases.items():
        dispatch.submit(key, row["input_ids"][0].tolist(), max_new_tokens=2, processor_inputs=row)
    dispatch._admit()
    contexts = {id(req.context): key for key, req in dispatch._active.items()}
    forward = dispatch.conditional.forward_step
    paged = {key: [] for key in cases}

    def capture(**kwargs):
        logits = forward(**kwargs)
        paged[contexts[id(kwargs["context"])]].append(logits)
        return logits

    monkeypatch.setattr(dispatch.conditional, "forward_step", capture)
    for _ in range(16):
        for key, token, _ in dispatch.step():
            seen[key].append(token)
        if seen == wanted:
            break
    assert seen == wanted
    for key, results in paged.items():
        for observed, expected in zip(results, direct_logits[key], strict=True):
            torch.testing.assert_close(observed, expected, atol=7e-5, rtol=3e-4)
    dispatch.submit("repeat", cases["text"]["input_ids"][0].tolist(), max_new_tokens=2,
                    processor_inputs=cases["text"])
    dispatch._admit()
    assert dispatch._active["repeat"].position == 0
    assert not dispatch._active["repeat"].pages


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_parakeet_terminal_query_keeps_uniform_attention(device):
    from gptqmodel_torch.parakeet import _relative_positions, _RelativeAttn

    attn = _RelativeAttn({"hidden_size": 1024, "attn_heads": 8, "attention_bias": False}).to(device)
    attn.bias_u.zero_()
    attn.bias_v.zero_()
    hidden = torch.randn(2, 9, 1024, device=device)
    valid = torch.arange(9, device=device)[None] < torch.tensor([[8], [7]], device=device)
    actual = attn(hidden, _relative_positions(hidden), valid)
    expected = attn.out(attn.v(hidden).mean(dim=1, keepdim=True))
    torch.testing.assert_close(actual[~valid], expected.expand_as(actual)[~valid], atol=2e-5, rtol=2e-5)
