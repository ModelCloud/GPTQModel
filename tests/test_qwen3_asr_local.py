# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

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
from gptqmodel.models.ports.qwen3_asr.modeling import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration
from tests.tiny_tokenizer import write_tiny_tokenizer


def tiny_model():
    return Qwen3ASRForConditionalGeneration(Qwen3ASRConfig(
        audio_token_id=61, eos_token_id=3, pad_token_id=0,
        audio_config={"d_model": 32, "encoder_ffn_dim": 64, "encoder_layers": 2, "encoder_attention_heads": 4,
                      "num_mel_bins": 16, "downsample_hidden_size": 4, "output_dim": 32, "n_window": 8,
                      "n_window_infer": 64, "max_position_embeddings": 8},
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 64},
    )).eval()


def prompt():
    return {
        "input_ids": torch.tensor([[2, 61, 61, 5, 7, 9, 10, 11, 12, 19]]),
        "input_features": torch.randn(1, 16, 16),
        "input_features_mask": torch.arange(16)[None].lt(10).long(),
        "attention_mask": torch.ones((1, 10), dtype=torch.long),
    }


@torch.no_grad()
def test_speech_padding_and_cache():
    model = tiny_model()
    data = prompt()
    one = model(**data, use_cache=False)
    data["input_features"][:, :, 10:] = float("nan")
    two = model(**data, use_cache=False)
    torch.testing.assert_close(one.logits, two.logits)
    opts = {"max_new_tokens": 3, "min_new_tokens": 3, "do_sample": False}
    assert torch.equal(model.generate(**data, **opts), model.generate(**data, use_cache=False, **opts))
    bad = dict(data, input_ids=data["input_ids"].masked_fill(data["input_ids"] == 61, 1))
    with pytest.raises(ValueError, match="Audio token count"):
        model(**bad)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_audio_quantization(tmp_path, method):
    model = tiny_model()
    model.save(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)
    (tmp_path / "processor_config.json").write_text(json.dumps({"feature_extractor": {"feature_size": 16}}))
    cfg = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    loaded = GPTQModel.load(str(tmp_path), quantization=cfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    data = prompt()
    loaded.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=0), backend=BACKEND.TORCH)
    dest = tmp_path / "quantized"
    loaded.save(str(dest))
    restored = GPTQModel.load(str(dest), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16)).model
    assert torch.isfinite(restored(**data).logits).all()
    assert restored.generate(**data, max_new_tokens=2).shape[-1] > data["input_ids"].shape[-1]
    for layer in restored.model.language_model.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 7
    assert restored.lm_head.weight is restored.get_input_embeddings().weight
    for key, value in model.model.audio_tower.state_dict().items():
        actual = restored.model.audio_tower.state_dict()[key]
        assert torch.equal(actual, value.to(actual.dtype))


@pytest.mark.parametrize("precomputed", [False, True])
@torch.no_grad()
def test_qwen3_audio_slots_preserve_clip_boundaries(precomputed):
    model = tiny_model()
    features = torch.randn(2, 16, 16)
    mask = torch.arange(16)[None] < torch.tensor([[8], [16]])
    options = {"input_features_mask": mask, "use_cache": False}
    if precomputed:
        options["mm_encoder_outputs"] = {"audio": model.get_audio_features(features, mask)}
    else:
        options["input_features"] = features
    ids = torch.tensor([[2, 61, 5, 5], [2, 61, 61, 5]])
    assert model(ids, **options).logits.isfinite().all()
    with pytest.raises(ValueError, match="clip boundaries"):
        model(ids.flip(0), **options)
