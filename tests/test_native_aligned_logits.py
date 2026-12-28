# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.bart.modeling_bart import BartConfig, BartForCausalLM, BartForConditionalGeneration
from gptqmodel.models.ports.native.whisper.modeling_whisper import (
    WhisperConfig,
    WhisperForCausalLM,
    WhisperForConditionalGeneration,
)
from gptqmodel.models.ports.runtime import BaseModelOutput


def _model(cls):
    config = BartConfig if cls in (BartForConditionalGeneration, BartForCausalLM) else WhisperConfig
    return cls(config(
        vocab_size=32, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=32, decoder_ffn_dim=32,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2,
    )).eval()


@pytest.mark.parametrize("cls", [BartForConditionalGeneration, WhisperForConditionalGeneration,
                                 BartForCausalLM, WhisperForCausalLM])
@torch.no_grad()
def test_aligned_half_loss_and_generation_projection(cls):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(191)
        model = _model(cls).half()
    ids = torch.arange(48).view(1, -1) % 16
    inputs = {"input_ids": ids}
    if model.config.is_encoder_decoder:
        memory = BaseModelOutput(last_hidden_state=torch.zeros(1, 4, 16, dtype=torch.float16))
        inputs = {"encoder_outputs": memory, "decoder_input_ids": ids}
    head = model.get_output_embeddings()
    # Opposite logits guarantee large finite losses on this ignored-label fixture.
    head.weight[30:].zero_()
    head.weight[30, 0], head.weight[31, 0] = 12000, -12000
    labels = torch.full_like(ids, 20)
    labels[:, 0] = -100
    dense = model(**inputs, labels=labels, use_cache=False)
    expected = torch.nn.functional.cross_entropy(dense.logits[0].double(), labels[0])
    assert expected.isfinite() and expected * 47 > torch.finfo(torch.float16).max
    assert dense.logits.dtype == torch.float16
    torch.testing.assert_close(dense.loss, expected.float())

    assert model._supports_logits_to_keep()
    projected = []
    hook = head.register_forward_pre_hook(lambda _, args: projected.append(args[0].shape[1]))
    try:
        last = model(**inputs, logits_to_keep=1, use_cache=False)
    finally:
        hook.remove()
    assert projected == [1]
    torch.testing.assert_close(last.logits, dense.logits[:, -1:])


@torch.no_grad()
def test_bart_causal_targets_are_aligned_with_selected_positions():
    model = _model(BartForCausalLM)
    ids = torch.tensor([[1, 4, 5], [6, 2, 7]])
    full = model(input_ids=ids, use_cache=False).logits
    for positions in (torch.tensor([[0, 2], [1, 0]]), ids > 4):
        selected = full[positions] if positions.dtype == torch.bool else full[torch.arange(2)[:, None], positions]
        targets = selected.argmax(-1)
        out = model(input_ids=ids, logits_to_keep=positions, labels=targets, use_cache=False)
        torch.testing.assert_close(out.logits, selected)
        expected = torch.nn.functional.cross_entropy(selected.reshape(-1, 32), targets.flatten())
        torch.testing.assert_close(out.loss, expected)


@torch.no_grad()
def test_bart_shared_vocabulary_resize_and_final_bias():
    model = _model(BartForConditionalGeneration)
    model.final_logits_bias.copy_(torch.arange(32))
    ids = torch.tensor([[0, 4, 2]])
    before = model(input_ids=ids).logits
    for size in (36, 28):
        table = model.resize_token_embeddings(size, mean_resizing=False)
        assert table is model.model.encoder.token_embedding is model.model.decoder.token_embedding
        assert table.weight is model.get_output_embeddings().weight
        assert model.final_logits_bias.shape == (1, size)
        assert torch.count_nonzero(model.final_logits_bias[:, 32:]) == 0
        logits = model(input_ids=ids).logits
        assert logits.shape[-1] == size
        torch.testing.assert_close(logits[:, :, :32], before[:, :, :size])


@pytest.mark.parametrize("cls", [WhisperForConditionalGeneration, WhisperForCausalLM])
@torch.no_grad()
def test_whisper_causal_prompt_attends_to_all_audio_frames(cls):
    model = _model(cls)
    memory = BaseModelOutput(last_hidden_state=torch.randn(2, 12, 16))
    ids = torch.tensor([[2, 3, 5, 7], [2, 4, 6, 8]])
    model.config._attn_implementation = "eager"
    expected = model(input_ids=ids, encoder_outputs=memory, use_cache=False).logits
    model.config._attn_implementation = "sdpa"
    options = {"encoder_outputs": memory, "use_cache": True, "is_causal": True}
    prompt = model(input_ids=ids[:, :-1], **options)
    step = model(input_ids=ids[:, -1:], cache=prompt.cache, **options)
    torch.testing.assert_close(step.logits, expected[:, -1:])
    torch.testing.assert_close(prompt.logits, expected[:, :-1])
    assert step.cache.cross_attention_cache.get_seq_length() == 12
