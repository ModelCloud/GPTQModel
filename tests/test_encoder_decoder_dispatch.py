# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from gptqmodel_torch.conditional_dispatch import ConditionalDispatchAdapter
from gptqmodel_torch.dispatch import ContinuousDispatch
from gptqmodel_torch.encoder_decoder import EncoderDecoderAdapter


def _case(family):
    shared = {
        "vocab_size": 32,
        "d_model": 16,
        "encoder_layers": 1,
        "decoder_layers": 2,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "encoder_ffn_dim": 24,
        "decoder_ffn_dim": 24,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 1,
    }
    if family == "bart":
        from gptqmodel.models.ports.native.bart.configuration_bart import BartConfig
        from gptqmodel.models.ports.native.bart.modeling_bart import BartForConditionalGeneration

        model_class = BartForConditionalGeneration
        config = BartConfig(max_position_embeddings=32, **shared)
        sources = [
            {"input_ids": torch.tensor([[3, 4, 0]]), "attention_mask": torch.tensor([[1, 1, 0]])},
            {"input_ids": torch.tensor([[8, 9, 10, 11]]), "attention_mask": torch.ones(1, 4, dtype=torch.long)},
        ]
    else:
        from gptqmodel.models.ports.native.whisper.configuration_whisper import WhisperConfig
        from gptqmodel.models.ports.native.whisper.modeling_whisper import WhisperForConditionalGeneration

        model_class = WhisperForConditionalGeneration
        config = WhisperConfig(max_source_positions=6, max_target_positions=16, num_mel_bins=4, **shared)
        sources = [{"input_features": torch.randn(1, 4, 12)} for _ in range(2)]

    config._attn_implementation = "eager"
    return model_class(config).eval(), sources


@pytest.mark.parametrize("family", ["bart", "whisper"])
@torch.no_grad()
def test_interleaved_encoder_decoder_requests_match_dense_logits(family):
    torch.manual_seed(13)
    model, sources = _case(family)
    prompt = [1, 3, 5]
    expected = []
    for source in sources:
        ids = torch.tensor([prompt])
        steps = []
        for _ in range(3):
            logits = model(**source, decoder_input_ids=ids, use_cache=False).logits[:, -1, :]
            steps.append(logits)
            ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), dim=-1)
        expected.append(steps)
    assert not torch.equal(expected[0][0], expected[1][0])

    calls = Counter()
    observed = []

    def count(name):
        def hook(module, args, result):
            calls[name] += 1

        return hook

    model.get_encoder().register_forward_hook(count("encoder"))
    for index, layer in enumerate(model.model.decoder.layers):
        layer.cross_attn.k.register_forward_hook(count(index))
    model.register_forward_hook(lambda module, args, result: observed.append(result.logits[:, -1, :]))
    scheduler = ContinuousDispatch(
        model, device="cpu", dtype=torch.float32, conditional=ConditionalDispatchAdapter(model), kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig())
    )

    scheduler.submit(0, prompt, processor_inputs=sources[0], max_new_tokens=3)
    events = list(scheduler.step())
    scheduler.submit(1, prompt, processor_inputs=sources[1], max_new_tokens=3)
    for _ in range(3):
        events.extend(scheduler.step())
    assert scheduler.step() == []

    assert [ident for ident, _, _ in events] == [0, 0, 1, 0, 1, 1]
    step = Counter()
    for (ident, token, done), logits in zip(events, observed, strict=True):
        reference = expected[ident][step[ident]]
        torch.testing.assert_close(logits, reference, rtol=1e-5, atol=1e-6)
        assert token == reference.argmax(-1).item()
        step[ident] += 1
        assert done == (step[ident] == 3)
    assert calls == {"encoder": 2, 0: 2, 1: 2}


@torch.no_grad()
def test_precomputed_encoder_outputs_and_cancelled_context():
    model, (source, _) = _case("bart")
    prompt = [1, 3]
    encoder_outputs = model.get_encoder()(**source)
    token = model(**source, decoder_input_ids=torch.tensor([prompt]), use_cache=False).logits[0, -1].argmax().item()
    scheduler = ContinuousDispatch(
        model, device="cpu", dtype=torch.float32, conditional=EncoderDecoderAdapter(model), kv=KVCacheConfig(backend="paged", tokens_per_page=1, attn="gather", radix=RadixConfig())
    )
    model.get_encoder().register_forward_pre_hook(lambda *args: pytest.fail("unexpected encoder execution"))
    scheduler.submit("request", prompt, processor_inputs=source, max_new_tokens=1)
    assert scheduler.cancel("request")
    scheduler.submit(
        "request",
        prompt,
        processor_inputs={"encoder_outputs": encoder_outputs, "attention_mask": source["attention_mask"]},
        max_new_tokens=1,
    )
    assert scheduler.step() == [("request", token, True)]


@pytest.mark.parametrize("family", ["bert", "bart_decoder", "mbart", "prophetnet", "gpt2"])
@torch.no_grad()
def test_standalone_decoder_reuses_request_private_encoder_projections(family):
    torch.manual_seed(23)
    if family == "bert":
        from gptqmodel.models.ports.bert_decoders.configuration import BertConfig
        from gptqmodel.models.ports.bert_decoders.modeling import BertLMHeadModel

        model = BertLMHeadModel(
            BertConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_hidden_layers=1,
                is_decoder=True,
                add_cross_attention=True,
            )
        ).eval()
        key_projection = model.bert.encoder.layer[0].cross_attn.self.k
    elif family == "bart_decoder":
        from gptqmodel.models.ports.native.bart.modeling_bart import BartForCausalLM

        encoder_model, _ = _case("bart")
        model = BartForCausalLM(encoder_model.config).eval()
        key_projection = model.model.decoder.layers[0].cross_attn.k
    elif family == "mbart":
        from gptqmodel.models.ports.seq_decoders import MBartConfig, MBartForCausalLM

        model = MBartForCausalLM(
            MBartConfig(vocab_size=32, d_model=16, decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=32)
        ).eval()
        key_projection = model.model.decoder.layers[0].cross_attn.k
    elif family == "prophetnet":
        from gptqmodel.models.ports.prophetnet import ProphetNetConfig, ProphetNetForCausalLM

        model = ProphetNetForCausalLM(
            ProphetNetConfig(
                vocab_size=32, hidden_size=16, num_decoder_layers=1, num_decoder_attention_heads=2, decoder_ffn_dim=32
            )
        ).eval()
        key_projection = model.prophetnet.decoder.layers[0].cross_attn.key_proj
    else:
        from gptqmodel.models.ports.native.gpt2.modeling_gpt2 import GPT2Config, GPT2LMHeadModel

        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=32, n_embd=16, n_head=2, n_layer=1, bos_token_id=1, eos_token_id=2, add_cross_attention=True
            )
        ).eval()
        key_projection = model.transformer.h[0].cross_attn.fused_qkv

    prompt = [3, 4]
    sources = [
        {"encoder_hidden_states": torch.randn(1, n, 16), "encoder_attention_mask": torch.arange(n)[None] != 1}
        for n in (4, 6)
    ]
    reference = []
    for source in sources:
        ids = torch.tensor([prompt])
        steps = []
        native_cache = None
        for _ in range(3):
            # ProphetNet's predictive relative-position bias depends on the query
            # length. Its native generation path uses single-token cached steps.
            if family == "prophetnet":
                output = model(
                    input_ids=ids if native_cache is None else ids[:, -1:],
                    **source,
                    cache=native_cache,
                    use_cache=True,
                )
                native_cache = output.cache
            else:
                output = model(input_ids=ids, **source, use_cache=False)
            logits = output.logits[:, -1]
            steps.append(logits)
            ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), dim=1)
        reference.append(steps)
    assert not torch.equal(reference[0][0], reference[1][0])
    observed = []
    projections = []
    key_projection.register_forward_hook(lambda *args: projections.append(1))
    model.register_forward_hook(lambda m, args, result: observed.append(result.logits[:, -1]))
    scheduler = ContinuousDispatch(
        model, device="cpu", dtype=torch.float32, conditional=ConditionalDispatchAdapter(model), kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig())
    )
    for ident, source in enumerate(sources):
        scheduler.submit(ident, prompt, processor_inputs=source, max_new_tokens=3)
    for i in range(3):
        for ident, token, _ in scheduler.step():
            logits = observed.pop(0)
            torch.testing.assert_close(logits, reference[ident][i], atol=1e-6, rtol=1e-5)
            assert token == logits.argmax(-1).item()
    assert len(projections) == 2
