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
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.musicgen.composite import (
    MusicgenConfig,
    MusicgenForConditionalGeneration,
    MusicgenMelodyConfig,
    MusicgenMelodyForConditionalGeneration,
)
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture(params=[False, True], ids=["musicgen", "melody"])
def model(request):
    cfg, cls = ((MusicgenMelodyConfig, MusicgenMelodyForConditionalGeneration) if request.param else
                (MusicgenConfig, MusicgenForConditionalGeneration))
    config = cfg(
        decoder={"hidden_size": 32, "ffn_dim": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                 "vocab_size": 64, "num_codebooks": 2, "pad_token_id": 64, "bos_token_id": 64,
                 "max_position_embeddings": 128, "dropout": 0},
        decoder_start_token_id=64, pad_token_id=64, bos_token_id=64,
        text_encoder={"d_model": 24, "d_kv": 8, "d_ff": 48, "num_heads": 3, "num_layers": 2,
                      "vocab_size": 64, "dropout_rate": 0},
        audio_encoder={"num_filters": 4, "hidden_size": 8, "codebook_dim": 8, "codebook_size": 64,
                       "upsampling_ratios": [2, 2], "num_lstm_layers": 1, "target_bandwidths": [96],
                       "kernel_size": 3, "last_kernel_size": 3},
        **({"chroma_length": 8} if request.param else {}),
    )
    return cls(config).eval()


def batch_for(model):
    ids = torch.randint(3, 55, (1, 11))
    codes = torch.randint(0, 64, (2, 24))
    data = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "decoder_input_ids": codes}
    if model.melody:
        data["input_features"] = torch.randn(1, 7, 12)
    return data


@torch.no_grad()
def test_composite_generation(model):
    data = batch_for(model)
    out = model(**data)
    assert out.logits.shape[0] == 2
    if model.melody:
        assert torch.isfinite(out.logits).all()
    else:
        codes = model.audio_encoder.encode(torch.randn(1, 1, 65), 2)
        assert codes.shape == (1, 2, 17)
    generation = {key: value for key, value in data.items() if key != "decoder_input_ids"}
    options = {"max_new_tokens": 7, "guidance_scale": 1, "do_sample": False}
    codes = model.generate(**generation, return_audio_codes=True, **options)
    wave = model.generate(**generation, **options)
    assert wave.shape == (1, 1, codes.shape[-1] * 4)
    torch.testing.assert_close(wave, model.audio_encoder.decode(codes))
    wrapped = MODEL_MAP[model.config.model_type](model=model, quantized=False, quantization=None)
    assert wrapped.extract_layers_node() == ["decoder.model.decoder.layers"]


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_composite_quantized_reload(tmp_path, model, method):
    write_tiny_tokenizer(tmp_path, vocab_size=64)
    model.save(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"sampling_rate": 32000}))
    wrapped = GPTQModel.load(str(tmp_path), quantization=method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"),
                              offload=OffloadConfig(enabled=False)), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = batch_for(model)
    if "input_features" in calibration:
        calibration["input_features"] = calibration["input_features"].bfloat16()
    wrapped.quantize(CalibrationConfig(dataset=[calibration], batch_size=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(str(output))
    loaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    for block in loaded.model.decoder.model.decoder.layers:
        assert sum(hasattr(module, "qweight") for module in block.modules()) == (6 if model.melody else 10)
    assert loaded.model(**calibration).logits.isfinite().all()
    generation = {key: value for key, value in calibration.items() if key != "decoder_input_ids"}
    audio = loaded.generate(**generation, max_new_tokens=5, guidance_scale=1, do_sample=False)
    assert audio.shape == (1, 1, 16)
    assert audio.isfinite().all()
