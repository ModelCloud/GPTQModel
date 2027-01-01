# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from torch import nn

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.cohere_asr_v2 import CohereAsrV2QModel
from gptqmodel.models.ports.cohere_asr_v2.modeling import CohereAsrV2Config, CohereAsrV2ForConditionalGeneration
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture
def config():
    return CohereAsrV2Config(
        encoder_config={
            "num_mel_bins": 16, "subsampling_factor": 8, "subsampling_conv_channels": 4,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "subsampling_act": "silu",
            "num_hidden_layers": 2, "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4,
            "hidden_act": "silu", "mlp_bias": True, "attention_bias": False, "attention_output_bias": True,
            "qk_norm": True, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "rms_norm_eps": 1e-6, "feed_forward_residual_scale": 0.5,
            "conv_kernel_size": 9, "convolution_bias": True,
        },
        decoder_config={
            "num_hidden_layers": 2, "hidden_size": 32, "encoder_hidden_size": 32,
            "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "vocab_size": 64,
        },
        alignment_head_config={
            "word_timestamp_layer": 0, "word_boundary_layer": 0, "hidden_size": 8,
            "vocab_size": 24, "kernel_size": 5, "word_boundary_dilations": [1, 2],
        },
        decoder_start_token_id=4,
    )


@torch.no_grad()
def test_speech_decoder_and_alignment(config):
    model = CohereAsrV2ForConditionalGeneration(config).eval()
    assert model.lm_head.weight is model.decoder.token_embedding.weight
    assert MODEL_MAP["cohere_asr_v2"] is CohereAsrV2QModel
    wrapper = CohereAsrV2QModel(model=model, quantized=False, quantization=None)
    assert wrapper.extract_layers_node() == ["decoder.layers"]
    plan = wrapper.module_plan()
    assert all(plan.find(name).quantize for name, mod in model.decoder.layers[0].named_modules()
               if isinstance(mod, nn.Linear))
    feats = torch.randn(2, 49, 16)
    mask = torch.arange(49)[None] < torch.tensor([[49], [31]])
    ids = torch.randint(5, 50, (2, 9))
    ids[:, 0] = 4
    speech = model.get_encoder()(feats, mask, output_hidden_states=True)
    alignment = model.get_alignment_logits(speech, feats, mask)
    assert alignment.word_timestamp_logits.shape == (2, 7, 24)
    assert alignment.word_boundary_logits.shape == (2, 49, 2)
    assert not alignment.word_boundary_logits[~mask].any()
    out = model(encoder_outputs=speech, decoder_input_ids=ids, use_cache=False)
    cached = model(encoder_outputs=speech, decoder_input_ids=ids[:, :-2], use_cache=True)
    next_tokens = model(encoder_outputs=speech, decoder_input_ids=ids[:, -2:], cache=cached.cache)
    torch.testing.assert_close(next_tokens.logits, out.logits[:, -2:])
    assert cached.cache.cross_attention_cache.get_seq_length() == speech.last_hidden_state.shape[1]
    opts = {"input_features": feats, "attention_mask": mask, "decoder_input_ids": ids, "max_new_tokens": 3}
    assert torch.equal(model.generate(**opts), model.generate(**opts, use_cache=False))
    generated = model.generate(**opts, return_alignment_logits=True)
    assert generated.alignment_logits.word_boundary_logits.shape == (2, 49, 2)
    torch.testing.assert_close(generated.alignment_logits.word_timestamp_logits, alignment.word_timestamp_logits)


@pytest.mark.parametrize("record", [False, True])
@torch.no_grad()
def test_speech_tuple_replay_and_cached_projections(config, record):
    model = CohereAsrV2ForConditionalGeneration(config).eval()
    feats = torch.randn(2, 49, 16)
    mask = torch.arange(49)[None] < torch.tensor([[49], [31]])
    ids = torch.tensor([[4, 5, 6, 7], [4, 8, 9, 10]])
    speech = model.get_encoder()(feats, mask, output_hidden_states=record)
    dense = model(encoder_outputs=speech, decoder_input_ids=ids, use_cache=False)
    targets = ids.clone()
    targets[0, -1] = -100
    labeled = model(encoder_outputs=speech.to_tuple(), decoder_input_ids=ids, labels=targets,
                    logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(labeled.logits, dense.logits)
    torch.testing.assert_close(labeled.loss, nn.functional.cross_entropy(dense.logits.transpose(1, 2), targets))
    torch.testing.assert_close(labeled.encoder_hidden_states, speech.hidden_states)
    rows, bridges = [], []
    hooks = [
        model.lm_head.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[1])),
        model.encoder_bridge.register_forward_pre_hook(lambda _, args: bridges.append(args[0].shape[1])),
    ]
    try:
        prefix = model(encoder_outputs=speech.to_tuple(), decoder_input_ids=ids[:, :-1], logits_to_keep=1)
        step = model(encoder_outputs=speech, decoder_input_ids=ids[:, -1:], cache=prefix.cache)
        torch.testing.assert_close(prefix.logits, dense.logits[:, -2:-1])
        torch.testing.assert_close(step.logits, dense.logits[:, -1:])
        assert rows == [1, 1]
        assert bridges == [speech.last_hidden_state.shape[1]]
        prefix.cache.is_updated[1] = False
        prefix.cache.cross_attention_cache.layers[1].reset()
        model(encoder_outputs=speech, decoder_input_ids=ids[:, -1:], cache=prefix.cache)
        assert len(bridges) == 2
    finally:
        for hook in hooks:
            hook.remove()


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_speech_quantization_roundtrip(tmp_path, config, method):
    model = CohereAsrV2ForConditionalGeneration(config).eval()
    model.save(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=config.vocab)
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "feature_extractor": {"feature_size": 16, "sampling_rate": 16000, "n_fft": 512, "win_length": 400,
                              "hop_length": 160, "preemphasis": 0.97, "max_audio_clip_s": 35},
    }))
    cfg = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapped = GPTQModel.load(str(tmp_path), quantization=cfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    data = {"input_features": torch.randn(1, 169, 16, dtype=torch.bfloat16),
            "attention_mask": torch.ones(1, 169, dtype=torch.bool),
            "decoder_input_ids": torch.randint(4, 55, (1, 24))}
    data["decoder_input_ids"][:, 0] = 4
    wrapped.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(str(output))
    loaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert loaded.model.lm_head.weight is loaded.model.decoder.token_embedding.weight
    for layer in loaded.model.decoder.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 11
    for key, orig in model.encoder.state_dict().items():
        stored = loaded.model.encoder.state_dict()[key]
        torch.testing.assert_close(stored, orig.to(stored.dtype), rtol=0, atol=0)
    assert loaded.model(**data).logits.isfinite().all()
    assert loaded.model.generate(**data, max_new_tokens=1).shape[-1] == 25
