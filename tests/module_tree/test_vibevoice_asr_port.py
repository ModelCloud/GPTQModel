# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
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
from gptqmodel.models.definitions.vibevoice_asr import VibeVoiceAsrQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeProcessor
from gptqmodel.models.ports.vibevoice_asr.checkpoint import checkpoint_key
from gptqmodel.models.ports.vibevoice_asr.configuration import VibeVoiceAsrConfig
from gptqmodel.models.ports.vibevoice_asr.modeling import VibeVoiceAsrForConditionalGeneration
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/vibevoice_asr/config.json"
PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
TOKENS = ["<unk>", "<s>", "</s>", "<pad>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>"]


def tiny_fields():
    audio = {"num_filters": 4, "depths": [1, 1, 1], "downsampling_ratios": [2, 2], "hidden_size": 8}
    return {
        "model_type": "vibevoice_asr", "architectures": ["VibeVoiceAsrForConditionalGeneration"],
        "acoustic_tokenizer_encoder_config": audio,
        "semantic_tokenizer_encoder_config": {**audio, "hidden_size": 12},
        "acoustic_tokenizer_chunk_size": 16,
        "text_config": {
            "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
            "tie_word_embeddings": False,
        },
        "audio_bos_token_id": 4, "audio_eos_token_id": 5, "audio_token_id": 6,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 3,
    }


def test_released_checkpoint_and_decoder_plan():
    config = VibeVoiceAsrConfig.from_dict(json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = VibeVoiceAsrForConditionalGeneration(config)
    inventory = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(inventory) == 901
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == "5ed267736d633b5c0971d744d6df61092d056af8ed4f199a34b8751dd56fea9c"
    assert config.acoustic_tokenizer_encoder_config.hop_length == 3200
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    assert all(checkpoint_key(name) == name for name in inventory)
    for name in (
        "acoustic_tokenizer_encoder.conv_layers.5.stage.7.ffn.linear2.weight",
        "semantic_tokenizer_encoder.stem.stage.2.mixer.conv.bias",
        "multi_modal_projector.semantic_linear_2.weight",
        "language_model.model.layers.27.self_attn.k_proj.bias",
        "language_model.lm_head.weight",
    ):
        assert checkpoint_key(name) in inventory
    plan = ModulePlan.from_tree(VibeVoiceAsrQModel.module_tree)
    for layer in model.model.language_model.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner).quantize} == PROJECTIONS
        assert all("!" in plan.find(owner).flags for owner in owners - PROJECTIONS)
        assert VibeVoiceAsrQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_chunked_audio_and_decoder_logits_match_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    fields = tiny_fields()
    with torch.random.fork_rng():
        torch.manual_seed(12)
        expected = transformers.VibeVoiceAsrForConditionalGeneration(
            transformers.VibeVoiceAsrConfig(**fields, attn_implementation="eager"),
        ).eval()
    actual = VibeVoiceAsrForConditionalGeneration(VibeVoiceAsrConfig(**fields, attn_implementation="eager")).eval()
    actual.load_state_dict({checkpoint_key(name): value for name, value in expected.state_dict().items()}, strict=True)
    audio = torch.linspace(-1, 1, 2 * 36).reshape(2, 1, 36)
    pad = torch.arange(36) < torch.tensor([[28], [36]])
    ids = torch.tensor([[3, 3, 1, 4] + [6] * 7 + [5, 11], [1, 4] + [6] * 9 + [5, 11]])
    tokens = {"input_ids": ids, "attention_mask": ids.ne(3), "input_values": audio, "padding_mask": pad}
    for sample in (False, True):
        with torch.random.fork_rng():
            torch.manual_seed(41)
            reference = expected(**tokens, sample=sample, use_cache=False)
            torch.manual_seed(41)
            native = actual(**tokens, sample=sample, use_cache=False)
        torch.testing.assert_close(native.audio_hidden_states, reference.audio_hidden_states)
        torch.testing.assert_close(native.logits, reference.logits, atol=2e-6, rtol=2e-5)
    chunked = actual.get_audio_features(audio, pad, sample=False)
    actual.model.audio_tower.chunk_size = audio.shape[-1]
    unchunked = actual.get_audio_features(audio, pad, sample=False)
    torch.testing.assert_close(chunked.pooler_output, unchunked.pooler_output)
    invalid = ids.clone()
    invalid[0, 4], invalid[1, 1] = 4, 6
    with pytest.raises(ValueError, match="each row"):
        actual(**{**tokens, "input_ids": invalid}, sample=False)


@torch.inference_mode()
def test_cpu_waveform_chunks_preserve_audio_frames():
    fields = tiny_fields() | {"acoustic_tokenizer_chunk_size": 65536}
    model = VibeVoiceAsrForConditionalGeneration(VibeVoiceAsrConfig(**fields)).eval()
    tower = model.model.audio_tower
    audio = torch.sin(torch.arange(32772).reshape(1, 1, -1) / 5) * 0.03
    observed = []
    stem = tower.acoustic_encoder.stages[0].conv
    with stem.register_forward_pre_hook(lambda module, inputs: observed.append(inputs[0].shape[-1])):
        actual = model.get_audio_features(audio, sample=False)
    assert observed == [32764, 8]
    tower.chunk_size = 2048
    expected = model.get_audio_features(audio, sample=False)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


@pytest.fixture
def nested_checkpoint(tmp_path):
    root, folder = tmp_path / "source", "checkpoints/asr"
    path = root / folder
    path.mkdir(parents=True)
    with torch.random.fork_rng():
        torch.manual_seed(27)
        model = VibeVoiceAsrForConditionalGeneration(VibeVoiceAsrConfig(**tiny_fields())).to(torch.bfloat16).eval()
    weights = model.state_dict()
    for native, released in {
        "model.language_model.layers.0.self_attn.q.weight": "language_model.model.layers.0.self_attn.q_proj.weight",
        "model.audio_tower.acoustic_encoder.stages.1.layers.0.mlp.up.weight":
            "acoustic_tokenizer_encoder.conv_layers.0.stage.0.ffn.linear1.weight",
        "model.audio_tower.semantic_projector.down.weight": "multi_modal_projector.semantic_linear_2.weight",
        "lm_head.weight": "language_model.lm_head.weight",
    }.items():
        assert checkpoint_key(released) == native
        weights[released] = weights.pop(native)
    model.save(path, state_dict=weights)
    tokenizer = Tokenizer(WordLevel({word: i for i, word in enumerate(TOKENS + ["Listen", "0", "00"])}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([AddedToken(word, special=True) for word in TOKENS])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "bos_token": "<s>",
        "eos_token": "</s>", "pad_token": "<pad>",
    }))
    (path / "chat_template.jinja").write_text("<s><|object_ref_start|><|box_start|><|object_ref_end|> Listen <|AUDIO_DURATION|>")
    (path / "processor_config.json").write_text(json.dumps({
        "processor_class": "VibeVoiceAsrProcessor", "feature_extractor": {"sampling_rate": 24000},
    }))
    return root, folder


@torch.inference_mode()
def test_public_processor_cache_and_structured_decode(nested_checkpoint, monkeypatch):
    from gptqmodel.models.ports.vibevoice_asr import processing

    root, folder = nested_checkpoint
    file_options = []
    resolve_file = processing.cached_file

    def record_file_options(src, filename, **kwargs):
        file_options.append((filename, kwargs))
        return resolve_file(src, filename, **kwargs)

    monkeypatch.setattr(processing, "cached_file", record_file_options)
    processor = NativeProcessor.load(root, subfolder=folder, local_files_only=True, auth="local-fixture")
    assert file_options == [
        ("processor_config.json", {"subfolder": folder, "local_files_only": True, "token": "local-fixture"}),
    ]
    model, info = NativeForSpeechSeq2Seq.load(
        root, subfolder=folder, local_files_only=True, dtype=torch.float32, output_loading_info=True,
    )
    assert isinstance(model, VibeVoiceAsrForConditionalGeneration)
    assert not any(info[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys"))
    assert type(processor.tokenizer).__module__.split(".")[0] == "tokenicer"
    waves = [torch.linspace(-0.02, 0.02, 31), torch.linspace(-0.09, 0.05, 48)]
    prepared = processor.apply_transcription_request(waves, sampling_rate=24000)
    prompts = processor.apply_transcription_request(waves, tokenize=False)
    torch.testing.assert_close(dict(prepared), dict(processor(prompts, waves)))
    assert prepared.input_ids.eq(6).sum(-1).tolist() == [8, 12]
    assert prepared.padding_mask.sum(-1).tolist() == [31, 48]
    opts = {"sample": False, "max_new_tokens": 3, "output_scores": True, "return_dict_in_generate": True, "eos_token_id": None}
    cached = model.generate(**prepared, **opts, use_cache=True)
    uncached = model.generate(**prepared, **opts, use_cache=False)
    assert torch.equal(cached.sequences, uncached.sequences)
    torch.testing.assert_close(cached.scores, uncached.scores)
    transcript = 'assistant\n[{"Start":0,"End":2,"Speaker":0,"Content":"Test"}, {"Start":2'
    assert processor._format_output(transcript, "parsed") == [{"Start": 0.0, "End": 2.0, "Speaker": 0, "Content": "Test"}]
    assert processor._format_output(transcript, "transcription_only") == "Test"
    with pytest.raises(ValueError, match="nonempty"):
        processor.apply_transcription_request([])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_decoder_reload_preserves_dense_audio(nested_checkpoint, tmp_path, method):
    root, folder = nested_checkpoint
    options = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(), "backend": BACKEND.TORCH,
    }
    quant = method(
        bits=4, group_size=16, sym=method is GPTQConfig, fallback=None, placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=method is GPTQConfig),
    )
    dense = GPTQModel.load(root, hub=HubConfig(subfolder=folder, offline=True), placement=PlacementConfig(device="cpu"), **options)
    model = GPTQModel.load(root, hub=HubConfig(subfolder=folder, offline=True), quantization=quant, **options)
    clips = [torch.sin(torch.arange(87) / f) * 0.03 for f in (5, 7, 9, 11)]
    rows = [model.processor.apply_transcription_request(clip) for clip in clips]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / method.__name__
    model.save(dest)
    assert inspect_checkpoint(dest).packed_projections == 14
    restored = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    projected = {name for name, module in restored.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert projected == {f"model.language_model.layers.{index}.{leaf}" for index in range(2) for leaf in PROJECTIONS}
    assert restored.model.lm_head.weight is not restored.model.get_input_embeddings().weight
    torch.testing.assert_close(restored.model.model.audio_tower.state_dict(), dense.model.model.audio_tower.state_dict(),
                               atol=0, rtol=0)
    torch.testing.assert_close(restored.model.lm_head.weight, dense.model.lm_head.weight, atol=0, rtol=0)
    torch.testing.assert_close(dict(restored.processor.apply_transcription_request(clips[0])), dict(rows[0]))
    with torch.inference_mode():
        before = model(**rows[0], sample=False, use_cache=False).logits
        after = restored(**rows[0], sample=False, use_cache=False).logits
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    assert torch.isfinite(after).all()
