# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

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
from gptqmodel.models.definitions.audioflamingo3 import AudioFlamingo3QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.audioflamingo3.checkpoint import checkpoint_key
from gptqmodel.models.ports.audioflamingo3.configuration import AudioFlamingo3Config
from gptqmodel.models.ports.audioflamingo3.modeling import AudioFlamingo3ForConditionalGeneration, audio_token_lengths
from gptqmodel.models.ports.audioflamingo3.processing import AudioFlamingo3Processor
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeProcessor
from gptqmodel.weight_loader import safe_open


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/audioflamingo3/config.json"
PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
FIELDS = {
    "architectures": ["AudioFlamingo3ForConditionalGeneration"],
    "audio_token_id": 4, "pad_token_id": 3,
    "audio_config": {
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_mel_bins": 8, "max_source_positions": 50, "model_type": "audioflamingo3_encoder",
    },
    "text_config": {
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 64, "model_type": "qwen2",
        "pad_token_id": 3, "bos_token_id": 1, "eos_token_id": 2,
    },
}


def test_released_tensor_inventory_and_plan():
    config = AudioFlamingo3Config.from_dict(json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = AudioFlamingo3ForConditionalGeneration(config)
    owners = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(owners) == 830
    assert hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest() == "3684b7adc753b5805e89588cbb29b8b0572264fbdd08449af282ac6fd5d72133"
    for name in owners:
        assert checkpoint_key(name) == name
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    plan = ModulePlan.from_tree(AudioFlamingo3QModel.module_tree)
    for layer in model.model.language_model.layers:
        names = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in names if plan.find(name).quantize} == PROJECTIONS
        assert all("!" in plan.find(name).flags for name in names - PROJECTIONS)
        assert not AudioFlamingo3QModel.awq_fold_declarations(None, layer)


def test_dense_logits_match_oracle_and_nested_audio_beam_expansion():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(39)
        reference = transformers.AudioFlamingo3ForConditionalGeneration(
            transformers.AudioFlamingo3Config(**FIELDS, attn_implementation="eager")
        ).eval()
    model = AudioFlamingo3ForConditionalGeneration(AudioFlamingo3Config(**FIELDS, attn_implementation="eager")).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)

    # First prompt owns two audio windows, and the second prompt owns one.
    lengths = torch.tensor([9, 7, 13])
    mel = torch.linspace(-0.8, 0.7, 3 * 8 * 100).view(3, 8, 100)
    mask = torch.arange(100) < lengths[:, None]
    assert audio_token_lengths(lengths).tolist() == [2, 2, 3]
    ids = torch.tensor([[1, 4, 4, 4, 4, 9], [3, 1, 4, 4, 4, 7]])
    inputs = {"input_ids": ids, "input_features": mel, "input_features_mask": mask, "attention_mask": ids.ne(3)}
    with torch.inference_mode():
        expected = reference(**inputs, use_cache=False)
        actual = model(**inputs, use_cache=False)
        torch.testing.assert_close(actual.audio_hidden_states, expected.audio_hidden_states, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
        for beams in (1, 2):
            settings = {"max_new_tokens": 3, "eos_token_id": None, "num_beams": beams}
            cached = model.generate(**inputs, use_cache=True, **settings)
            uncached = model.generate(**inputs, use_cache=False, **settings)
            assert torch.equal(cached, uncached)
        with pytest.raises(ValueError, match="placeholders"):
            model.generate(**{**inputs, "input_ids": ids.roll(1, dims=0).masked_fill(ids.eq(4), 8)})


@pytest.fixture
def checkpoint(tmp_path):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    root = tmp_path / "source"
    subfolder = "snapshots/test"
    with torch.random.fork_rng():
        torch.manual_seed(51)
        model = AudioFlamingo3ForConditionalGeneration(AudioFlamingo3Config(**FIELDS))
    destination = root / subfolder
    model.save(destination)
    tokens = ["<unk>", "<s>", "</s>", "<pad>", "<sound>", "listen", "transcribe"]
    tokenizer = Tokenizer(WordLevel(vocab={value: i for i, value in enumerate(tokens)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([AddedToken(value, special=True) for value in tokens[:5]])
    tokenizer.save(str(destination / "tokenizer.json"))
    (destination / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "bos_token": "<s>",
        "eos_token": "</s>", "pad_token": "<pad>", "padding_side": "right",
    }))
    (destination / "chat_template.jinja").write_text("<s><sound>transcribe")
    (destination / "processor_config.json").write_text(json.dumps({
        "processor_class": "AudioFlamingo3Processor",
        "feature_extractor": {
            "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 8,
            "sampling_rate": 16000, "chunk_length": 1, "hop_length": 160, "n_fft": 400,
        },
    }))
    return root, subfolder


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_audio_processor_and_public_packed_replay(checkpoint, tmp_path, quantizer):
    source, subfolder = checkpoint
    processor = NativeProcessor.load(source, subfolder=subfolder, local_files_only=True)
    assert isinstance(processor, AudioFlamingo3Processor)
    dense = NativeForSpeechSeq2Seq.load(source, subfolder=subfolder, local_files_only=True, dtype=torch.float32)
    assert isinstance(dense, AudioFlamingo3ForConditionalGeneration)
    waves = [torch.sin(torch.arange(length) / 5) for length in (17070, 9700)]
    batch = processor.apply_transcription_request(waves)
    assert batch.input_features_mask.sum(-1).tolist() == [100, 7, 61]
    assert batch.input_ids.eq(4).sum(-1).tolist() == [27, 15]
    assert not batch.attention_mask[1, 0]
    assert processor.tokenizer.__class__.__module__.startswith("tokenicer.")
    single = processor.apply_transcription_request(waves[1])
    for result in (
        processor.apply_transcription_request(waves[1].tolist()),
        processor(text="<s><sound>transcribe", audio=waves[1].tolist()),
    ):
        torch.testing.assert_close(dict(result), dict(single), atol=0, rtol=0)
    with pytest.raises(ValueError, match="at least one"):
        processor.apply_transcription_request([])

    common = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn()}
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    model = GPTQModel.load(source, quantization=config, hub=HubConfig(subfolder=subfolder, offline=True), **common)
    model.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    model.save(destination)
    with safe_open(destination / "model.safetensors", framework="pt") as file:
        assert {key for key in file.keys() if key.endswith(".qweight")} == {
            f"model.language_model.layers.{layer}.{owner}.qweight" for layer in range(2) for owner in PROJECTIONS
        }
        for key in ("model.audio_tower.conv1.weight", "model.multi_modal_projector.input_projection.weight", "lm_head.weight"):
            actual = file.get_tensor(key)
            torch.testing.assert_close(actual, dense.state_dict()[key].to(actual), atol=0, rtol=0)
    loaded = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **common)
    for name, tensor in loaded.processor.apply_transcription_request(waves).items():
        torch.testing.assert_close(tensor, batch[name], atol=0, rtol=0)
    before = model.generate(**batch, max_new_tokens=3, use_cache=True, return_dict_in_generate=True, output_scores=True)
    after = loaded.generate(**batch, max_new_tokens=3, use_cache=True, return_dict_in_generate=True, output_scores=True)
    torch.testing.assert_close(before.sequences, after.sequences, atol=0, rtol=0)
    torch.testing.assert_close(before.scores, after.scores, atol=0, rtol=0)
    assert all(torch.isfinite(score).all() for score in after.scores)


@torch.no_grad()
def test_audio_windows_stay_with_their_prompt():
    model = AudioFlamingo3ForConditionalGeneration(AudioFlamingo3Config(**FIELDS, attn_implementation="eager")).eval()
    audio = {"input_features": torch.randn(2, 8, 100),
                 "input_features_mask": torch.arange(100) < torch.tensor([9, 13])[:, None]}
    ids = torch.tensor([[1, 4, 4, 4, 9], [1, 4, 4, 7, 9]])
    with pytest.raises(ValueError, match="split one window"):
        model(input_ids=ids, **audio)
    with pytest.raises(ValueError, match="split one window"):
        model.generate(input_ids=ids, **audio, max_new_tokens=1)
    grouped = torch.tensor([[1, 4, 4, 4, 4, 4], [1, 5, 6, 7, 8, 9]])
    assert model(input_ids=grouped, **audio).logits.isfinite().all()
