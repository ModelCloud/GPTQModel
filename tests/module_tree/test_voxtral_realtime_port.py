# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.voxtral_realtime import VoxtralRealtimeQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeProcessor
from gptqmodel.models.ports.voxtral_realtime.configuration import VoxtralRealtimeConfig
from gptqmodel.models.ports.voxtral_realtime.modeling import VoxtralRealtimeForConditionalGeneration, checkpoint_key
from gptqmodel.models.ports.voxtral_realtime.processing import VoxtralRealtimeProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/voxtral_realtime/config.json"
PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
GEOMETRY = {
    "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 11,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
}
FEATURES = {"feature_size": 8, "n_fft": 400, "win_length": 400, "hop_length": 160, "sampling_rate": 16000}
TOKENS = ["<unk>", "<s>", "</s>", "<pad>", "[STREAMING_PAD]"]


def tiny_fields():
    return {
        "model_type": "voxtral_realtime", "architectures": ["VoxtralRealtimeForConditionalGeneration"],
        "audio_config": GEOMETRY | {"num_mel_bins": 8, "num_key_value_heads": 4},
        "text_config": GEOMETRY | {"vocab_size": 32},
        "pad_token_id": 3,
    }


def test_released_weights_and_quantization_plan():
    config = VoxtralRealtimeConfig.from_dict(json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = VoxtralRealtimeForConditionalGeneration(config)
    weights = {name: list(value.shape) for name, value in model.state_dict().items()
               if name not in model._tied_weights_keys}
    assert len(weights) == 711
    assert hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest() == (
        "cb486405fb107c747627f0a972c9d0eff74337074f029b802fa1031df5d47ed3"
    )
    assert model.lm_head.weight is model.get_input_embeddings().weight
    assert checkpoint_key("audio_tower.layers.31.mlp.down_proj.bias") in weights
    assert checkpoint_key("multi_modal_projector.linear_2.weight") in weights
    assert all(checkpoint_key(key) == key for key in weights)
    assert checkpoint_key("language_model.model.layers.25.ada_rms_norm.linear2.weight") in weights

    plan = ModulePlan.from_tree(VoxtralRealtimeQModel.module_tree)
    for layer in model.model.language_model.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner).quantize} == PROJECTIONS
        assert all("!" in plan.find(owner).flags for owner in owners - PROJECTIONS)
        assert VoxtralRealtimeQModel.awq_fold_declarations(None, layer) == []


def test_logits_match_the_transformers_oracle():
    from transformers import VoxtralRealtimeConfig as ReferenceConfig
    from transformers import VoxtralRealtimeForConditionalGeneration as ReferenceModel

    fields = tiny_fields()
    with torch.random.fork_rng():
        torch.manual_seed(23)
        reference = ReferenceModel(ReferenceConfig(**fields, attn_implementation="eager")).eval()
    model = VoxtralRealtimeForConditionalGeneration(VoxtralRealtimeConfig(**fields, attn_implementation="eager")).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    x = torch.linspace(-1, 1, 8 * 8 * 16).reshape(1, 8, 128)
    ids = torch.arange(16).unsqueeze(0)
    with torch.inference_mode():
        expected = reference(input_ids=ids, input_features=x, num_delay_tokens=6, use_cache=False)
        actual = model(input_ids=ids, input_features=x, num_delay_tokens=6, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)


@pytest.fixture
def nested_checkpoint(tmp_path):
    root = tmp_path / "release"
    subfolder = "snapshots/fixture"
    path = root / subfolder
    path.mkdir(parents=True)
    with torch.random.fork_rng():
        torch.manual_seed(41)
        model = VoxtralRealtimeForConditionalGeneration(VoxtralRealtimeConfig(**tiny_fields()))
    model.config.save(path)
    weights = model.state_dict()
    weights.pop("lm_head.weight")
    for native, release in {
        "model.language_model.layers.0.self_attn.q.weight": "language_model.model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.delay_gate.gate_down_projection.weight":
            "language_model.model.layers.0.ada_rms_norm.linear2.weight",
        "model.audio_tower.final_layernorm.weight": "audio_tower.norm.weight",
        "model.multi_modal_projector.up.weight": "multi_modal_projector.linear_1.weight",
    }.items():
        weights[release] = weights.pop(native)
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    vocab = {token: index for index, token in enumerate(TOKENS + ["hello", "world"] + [f"w{i}" for i in range(7, 32)])}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in TOKENS])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "bos_token": "<s>",
        "eos_token": "</s>", "pad_token": "<pad>",
    }))
    (path / "processor_config.json").write_text(json.dumps({
        "processor_class": "VoxtralRealtimeProcessor", "feature_extractor": FEATURES,
    }))
    return root, subfolder


def test_chunked_generation_matches_causal_offline_and_reloads_processor(nested_checkpoint):
    root, subfolder = nested_checkpoint
    model = GPTQModel.load(root, placement=PlacementConfig(device="cpu"), hub=HubConfig(subfolder=subfolder, offline=True),
                           attn=EagerAttn(), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    native, report = NativeForSpeechSeq2Seq.load(root, subfolder=subfolder, local_files_only=True,
                                                dtype=torch.float32, output_loading_info=True)
    assert isinstance(native, VoxtralRealtimeForConditionalGeneration)
    assert not report["missing_keys"] and not report["unexpected_keys"] and not report["mismatched_keys"]
    p = NativeProcessor.load(root, subfolder=subfolder, local_files_only=True)
    assert isinstance(p, VoxtralRealtimeProcessor)
    # Signed PCM samples produce identical offline and online mel windows.
    waveform = (torch.sin(torch.arange(16000) / 100) * 4096).floor() / 32768
    offline = p(waveform)
    initial = p(waveform[:p.num_samples_first_audio_chunk], is_streaming=True)
    next_offset = p.raw_audio_length_per_tok * (p.num_delay_tokens + 1) - p.n_fft // 2
    chunks = [initial]
    for offset in (next_offset, next_offset + p.raw_audio_length_per_tok):
        chunks.append(p(waveform[offset:offset + p.num_samples_per_audio_chunk],
                        is_streaming=True, is_first_audio_chunk=False))
    features = torch.cat([chunk.input_features for chunk in chunks], dim=-1)
    torch.testing.assert_close(features, offline.input_features[..., :features.shape[-1]])
    assert torch.equal(initial.input_ids, offline.input_ids)
    n = initial.input_ids.shape[-1]
    with torch.inference_mode():
        projected = model.model.get_audio_features(offline.input_features)
        prefix = model.model(input_ids=initial.input_ids, audio_embeddings=projected[:, :n], use_cache=True)
        cache = prefix.cache
        assert cache.get_seq_length() == n > model.config.text_config.sliding_window
        assert cache.layers[0].keys.shape[-2] < n
        next_ids = torch.cat((initial.input_ids, torch.tensor([[5]])), dim=-1)
        continuation = model.model.prepare_inputs_for_generation(
            next_ids, next_sequence_length=1, cache=cache, audio_embeddings=projected,
        )
        torch.testing.assert_close(continuation["audio_embeddings"], projected[:, n:n + 1])
        assert torch.equal(model.generate(**offline, max_new_tokens=3, eos_token_id=None)[:, n:],
                           model.generate(**offline, max_new_tokens=3, eos_token_id=None, use_cache=False)[:, n:])
        model.model.config.eos_token_id = None
        streamed = torch.cat(list(model.generate_stream(iter(chunks))), dim=-1)
        generated = model.generate(**offline, max_new_tokens=3, eos_token_id=None)[:, n:]
    assert torch.equal(streamed, generated)
    with pytest.raises(ValueError, match="waveform samples"):
        p(waveform[:100], is_streaming=True)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_public_packed_round_trip(tmp_path, nested_checkpoint, method):
    root, subfolder = nested_checkpoint
    common = {'backend': BACKEND.TORCH, 'attn': EagerAttn(), 'dtypes': DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, sym=method is GPTQConfig, placement=PlacementConfig(device="cpu"),
                   offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    model = GPTQModel.load(root, hub=HubConfig(subfolder=subfolder, offline=True), quantization=quant, **common)
    waveform = torch.sin(torch.arange(15000) / 160) / 8
    sample = model.processor(waveform)
    captured = model.prepare_dataset([sample])[0]
    assert captured["input_ids"].shape[-1] * model.config.audio_length_per_tok == sample.input_features.shape[-1]
    assert captured["input_ids"][0, -1] == model.processor.stream_pad_id
    model.quantize(CalibrationConfig(dataset=[sample], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    out = tmp_path / method.__name__
    model.save(out)
    assert inspect_checkpoint(out).packed_projections == 14
    reloaded = GPTQModel.load(out, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **common)
    assert reloaded.model.lm_head.weight is reloaded.model.get_input_embeddings().weight
    assert {name for name, module in reloaded.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"model.language_model.layers.{idx}.{leaf}" for idx in range(2) for leaf in PROJECTIONS
    }
    torch.testing.assert_close(dict(reloaded.processor(waveform)), dict(sample))
    result = reloaded.generate(**sample, max_new_tokens=2, return_dict_in_generate=True, output_scores=True)
    assert result.scores
    assert all(torch.isfinite(score).all() for score in result.scores)
