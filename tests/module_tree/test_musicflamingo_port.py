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
from gptqmodel.models.definitions.musicflamingo import MusicFlamingoQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.audioflamingo3.checkpoint import checkpoint_key
from gptqmodel.models.ports.musicflamingo.configuration import MusicFlamingoConfig
from gptqmodel.models.ports.musicflamingo.modeling import MusicFlamingoForConditionalGeneration
from gptqmodel.models.ports.musicflamingo.processing import MusicFlamingoProcessor
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeProcessor
from gptqmodel.weight_loader import safe_open


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/musicflamingo/config.json"
PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
TINY = {
    "audio_token_id": 4, "audio_bos_token_id": 5, "audio_eos_token_id": 6, "head_dim": 32,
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


def test_released_owners_and_decoder_quantization_plan():
    config = MusicFlamingoConfig.from_dict(json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = MusicFlamingoForConditionalGeneration(config)
    owners = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(owners) == 830
    assert hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest() == "3684b7adc753b5805e89588cbb29b8b0572264fbdd08449af282ac6fd5d72133"
    assert len([name for name in owners if name.startswith("model.audio_tower.")]) == 487
    assert all(checkpoint_key(name) == name for name in owners)
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    plan = ModulePlan.from_tree(MusicFlamingoQModel.module_tree)
    for layer in model.model.language_model.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == PROJECTIONS
        assert all("!" in plan.find(name).flags for name in owners - PROJECTIONS)
        assert not MusicFlamingoQModel.awq_fold_declarations(None, layer)


def test_timestamped_audio_and_left_padded_prompt_match_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(82)
        reference = transformers.MusicFlamingoForConditionalGeneration(
            transformers.MusicFlamingoConfig(**TINY, attn_implementation="eager")
        ).eval()
    model = MusicFlamingoForConditionalGeneration(MusicFlamingoConfig(**TINY, attn_implementation="eager")).eval()
    model.load_state_dict({checkpoint_key(key): value for key, value in reference.state_dict().items()}, strict=True)

    ids = torch.tensor([[1, 5, 4, 4, 4, 4, 6, 9], [3, 1, 5, 4, 4, 4, 6, 8]])
    mel = torch.linspace(-0.8, 0.7, 3 * 8 * 100).reshape(3, 8, 100)
    lengths = torch.tensor([9, 7, 13])
    mask = torch.arange(100) < lengths[:, None]
    batch = {"input_ids": ids, "input_features": mel, "input_features_mask": mask, "attention_mask": ids.ne(3)}
    with torch.inference_mode():
        expected = reference(**batch, use_cache=False)
        actual = model(**batch, use_cache=False)
        torch.testing.assert_close(actual.audio_hidden_states, expected.audio_hidden_states, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
        from_embeds = model(
            **{key: value for key, value in batch.items() if key != "input_ids"},
            inputs_embeds=model.get_input_embeddings()(ids), use_cache=False,
        )
        torch.testing.assert_close(from_embeds.logits, actual.logits, atol=0, rtol=0)

        for beams in (1, 2):
            settings = {"max_new_tokens": 3, "eos_token_id": None, "num_beams": beams}
            assert torch.equal(
                model.generate(**batch, use_cache=True, **settings), model.generate(**batch, use_cache=False, **settings),
            )


def test_window_assignment_rejects_crossed_spans_and_ignores_empty_tail():
    model = MusicFlamingoForConditionalGeneration(MusicFlamingoConfig(**TINY)).eval()
    mel = torch.randn(4, 8, 100)
    mask = torch.arange(100) < torch.tensor([9, 7, 13, 1])[:, None]
    ids = torch.tensor([[1, 5, 4, 4, 4, 4, 6, 5, 4, 4, 4, 6, 8]])
    with torch.inference_mode():
        ordinary = model.get_audio_features(mel[:3], mask[:3], input_ids=ids).pooler_output
        empty_tail = model.get_audio_features(mel, mask, input_ids=ids).pooler_output
        torch.testing.assert_close(empty_tail, ordinary, atol=1e-6, rtol=1e-5)
        crossed = torch.tensor([[1, 5, 4, 6, 5, 4, 4, 4, 4, 4, 4, 6, 8]])
        with pytest.raises(ValueError, match="cross prompt audio spans"):
            model.get_audio_features(mel, mask, input_ids=crossed)
        with pytest.raises(ValueError, match="token count"):
            model.get_audio_features(mel, mask, input_ids=ids.masked_fill(ids.eq(4), 0))
        with pytest.raises(ValueError, match="require prompt tokens"):
            model.get_audio_features(mel, mask)


@pytest.fixture
def checkpoint(tmp_path):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    with torch.random.fork_rng():
        torch.manual_seed(83)
        model = MusicFlamingoForConditionalGeneration(MusicFlamingoConfig(**TINY))
    destination = tmp_path / "source"
    model.save(destination)
    tokens = ["<unk>", "<s>", "</s>", "<pad>", "<sound>", "<|sound_bos|>", "<|sound_eos|>", "listen"]
    tokenizer = Tokenizer(WordLevel(vocab={value: i for i, value in enumerate(tokens)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([AddedToken(value, special=True) for value in tokens[:7]])
    tokenizer.save(str(destination / "tokenizer.json"))
    (destination / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "bos_token": "<s>",
        "eos_token": "</s>", "pad_token": "<pad>", "padding_side": "right",
    }))
    (destination / "chat_template.jinja").write_text("<s><sound>listen")
    (destination / "processor_config.json").write_text(json.dumps({
        "processor_class": "MusicFlamingoProcessor",
        "feature_extractor": {
            "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 8,
            "sampling_rate": 16000, "chunk_length": 1, "hop_length": 160, "n_fft": 400,
        },
    }))
    return destination


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_processor_boundaries_and_packed_reload(checkpoint, tmp_path, quantizer):
    processor = NativeProcessor.load(checkpoint, local_files_only=True)
    assert isinstance(processor, MusicFlamingoProcessor)
    assert type(processor.tokenizer).__module__.startswith("tokenicer.")
    dense = NativeForSpeechSeq2Seq.load(checkpoint, local_files_only=True, dtype=torch.float32)
    assert isinstance(dense, MusicFlamingoForConditionalGeneration)
    waves = [torch.sin(torch.arange(length) / 5) for length in (17070, 9700)]
    batch = processor.apply_transcription_request(waves, output_labels=True)
    assert batch.input_features_mask.sum(-1).tolist() == [100, 7, 61]
    assert batch.input_ids[0].tolist() == [1, 5] + [4] * 27 + [6, 7]
    assert batch.input_ids[1].tolist() == [3] * 12 + [1, 5] + [4] * 15 + [6, 7]
    assert batch.labels[0].tolist() == [1] + [-100] * 29 + [7]
    assert batch.labels[1].tolist() == [-100] * 12 + [1] + [-100] * 17 + [7]
    batch.pop("labels")

    common = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn()}
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    model = GPTQModel.load(checkpoint, quantization=config, hub=HubConfig(offline=True), **common)
    model.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    model.save(destination)
    with safe_open(destination / "model.safetensors", framework="pt") as file:
        assert {key for key in file.keys() if key.endswith(".qweight")} == {
            f"model.language_model.layers.{layer}.{owner}.qweight" for layer in range(2) for owner in PROJECTIONS
        }
        for key in ("model.audio_tower.conv1.weight", "model.multi_modal_projector.input_projection.weight", "lm_head.weight"):
            torch.testing.assert_close(file.get_tensor(key), dense.state_dict()[key].to(file.get_tensor(key)), atol=0, rtol=0)
    loaded = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **common)
    torch.testing.assert_close(
        loaded.model.model.audio_rotary_emb.inv_freq, dense.model.audio_rotary_emb.inv_freq, atol=0, rtol=0,
    )
    torch.testing.assert_close(dict(loaded.processor.apply_transcription_request(waves)), dict(batch), atol=0, rtol=0)
    settings = {"max_new_tokens": 3, "use_cache": True, "return_dict_in_generate": True, "output_scores": True}
    before = model.generate(**batch, **settings)
    after = loaded.generate(**batch, **settings)
    torch.testing.assert_close(before.sequences, after.sequences, atol=0, rtol=0)
    torch.testing.assert_close(before.scores, after.scores, atol=0, rtol=0)
    assert all(torch.isfinite(score).all() for score in after.scores)
