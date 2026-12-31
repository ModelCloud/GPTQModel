# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from gptqmodel_torch.dispatch import ContinuousBatcher
from gptqmodel_torch.lfm3_omni_dispatch import Lfm3OmniDispatch, OmniAudioFrame


class _OmniProbe:
    training = False
    device = torch.device("cpu")
    processor_options = {"input_features", "audio_out_codes"}
    config = {
        "audio_token_id": 8, "image_token_id": 9, "audio_start_token_id": 10, "audio_out_token_id": 11,
        "mixed_start_token_id": 12, "text_end_token_id": 13, "video_token_id": 14, "audio_eos_code": 7,
        "interleaved_n_text": 1, "interleaved_n_audio": 1,
    }

    def __init__(self):
        self.code_inputs = []
        self.history_inputs = []
        self.mask_shapes = []

    def _text_dispatch_settings(self, **options):
        return {
            "device": self.device, "dtype": torch.float32, "vocab_size": 16,
            "model_masks": True, "layer_count": 2, "layer_windows": (None, 2), **options,
        }

    def _text_forward(self, input_ids, **kwargs):
        return self(input_ids, **kwargs)

    def __call__(self, input_ids, *, attention_mask, cache, audio_out_codes=None, input_features=None, **kwargs):
        physical = input_ids.float().clone()
        if audio_out_codes is not None:
            self.code_inputs.append(audio_out_codes.tolist())
            physical[input_ids == 11] += audio_out_codes.sum(-1).to(physical)
        if input_features is not None:
            physical[input_ids == 8] += input_features.flatten().to(physical)
        codes = physical[:, None, :, None]
        _, full = cache.update(codes, codes, 0)
        _, local = cache.update(codes, codes, 1)
        self.mask_shapes.append((attention_mask.size(-1), full.size(-2), local.size(-2)))
        score = (full.sum((1, 2, 3)).long() % 3 + 3)[:, None, None].expand(-1, input_ids.size(1), 1)
        logits = physical.new_zeros(*input_ids.shape, 16).scatter_(-1, score, 3.0)
        logits[..., 8] = 9.0  # An input placeholder cannot win text selection.
        logits[..., 10] = 1.0
        logits[:, :, 13] = (input_ids == 12).float() * 5.0 + (physical == 32).float() * 5.0
        return SimpleNamespace(logits=logits, last_hidden_state=physical[..., None])

    def sample_audio_frame(self, hidden, *, generator=None, temperature, top_k, repetition_penalty, history):
        self.history_inputs.append(None if history is None else history.tolist())
        if hidden >= 11 and hidden != 13:
            return hidden.new_tensor([7, 2, 3], dtype=torch.long)
        if generator is not None:
            return torch.randint(1, 7, (3,), device=hidden.device, generator=generator)
        return hidden.new_tensor([1, 2, 3], dtype=torch.long)


def _finish(dispatcher, *, steps=20):
    events = []
    for _ in range(steps):
        events.extend(dispatcher.step())
    return events


def test_omni_interleaves_audio_with_radix_text_and_keeps_codes_private():
    model = _OmniProbe()
    dispatch = Lfm3OmniDispatch(model, kv=KVCacheConfig(backend="paged", tokens_per_page=1, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    dispatch.submit("warm", [1, 2, 3], max_new_tokens=1)
    assert _finish(dispatch) == [("warm", 3, True)]
    assert dispatch._prefix
    dispatch.submit("text", [1, 2, 4], max_new_tokens=2)
    dispatch.submit("audio", [1, 2], max_new_tokens=3, generation_mode="audio", audio_repetition_penalty=1.1)
    assert dispatch.step() == [
        ("text", 4, False), ("audio", OmniAudioFrame(11, (1, 2, 3)), False),
    ]
    assert dispatch._active["text"].pages[0].indexed
    assert not any(page.indexed for page in dispatch._active["audio"].pages)
    assert dispatch.step() == [
        ("text", 5, True), ("audio", OmniAudioFrame(11, (7, 7, 7), is_eos=True), False),
    ]
    assert dispatch.step() == [("audio", 13, True)]
    assert model.code_inputs == [[[1, 2, 3]], [[7, 7, 7]]]
    assert model.history_inputs == [None, [[1, 2, 3]]]
    assert (5, 5, 2) in model.mask_shapes


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_omni_media_marker_and_text_end_start_the_audio_tail_in_worker(device):
    model = _OmniProbe()
    model.device = torch.device(device)
    dispatch = Lfm3OmniDispatch(model, kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    prepared = {"input_ids": torch.tensor([[0, 8, 2]], device=device),
                "attention_mask": torch.tensor([[0, 1, 1]], device=device),
                "input_features": torch.tensor([5.0], device=device)}
    with ContinuousBatcher(dispatch) as batcher:
        bad = batcher.submit([8], max_new_tokens=1)
        bad_mask = batcher.submit([0, 8, 2], max_new_tokens=1, processor_inputs={
            **prepared, "attention_mask": torch.tensor([[0, 1, 0]], device=device),
        })
        result = batcher.submit([0, 8, 2], max_new_tokens=3, eos_token_ids=[13], processor_inputs=prepared,
                                generation_mode="interleaved", audio_seed=905)
        with pytest.raises(ValueError, match="speech placeholders"):
            bad.result(timeout=5)
        with pytest.raises(ValueError, match="contiguous left-padded"):
            bad_mask.result(timeout=5)
        events = result.result(timeout=5)
    assert events[0] == 13
    assert isinstance(events[1], OmniAudioFrame) and not events[1].is_eos
    assert events[2] == OmniAudioFrame(11, (7, 7, 7), is_eos=True)
    assert prepared["input_ids"].tolist() == [[0, 8, 2]]
    assert prepared["attention_mask"].tolist() == [[0, 1, 1]]


def test_omni_seed_does_not_depend_on_other_active_speech_rows():
    dispatch = Lfm3OmniDispatch(_OmniProbe(), kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    dispatch.submit("solo", [1, 2], max_new_tokens=2, generation_mode="audio", audio_seed=81)
    expected = [event for _, event, _ in _finish(dispatch)]
    dispatch.submit("concurrent", [1, 3], max_new_tokens=2, generation_mode="audio", audio_seed=82)
    dispatch.submit("target", [1, 2], max_new_tokens=2, generation_mode="audio", audio_seed=81)
    assert [event for request, event, _ in _finish(dispatch) if request == "target"] == expected
