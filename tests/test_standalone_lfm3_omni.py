# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel_torch import KVCacheConfig, RadixConfig


def _create_source(root):
    from gptqmodel import SaveConfig, ShardConfig
    from gptqmodel.models.ports.lfm3_omni.configuration_liquid_codec import LiquidCodecConfig
    from gptqmodel.models.ports.lfm3_omni.modeling_liquid_codec import LiquidCodecModel
    from tests.test_lfm3_omni_local_port import tiny_model, tiny_processor

    source = root / "source"
    with torch.random.fork_rng(devices=[]):
        native = tiny_model().half()
        with torch.no_grad():
            # Keep the reduced-width FP16 encoder active through all three convolutions.
            for weight in native.model.audio_encoder.downsample.parameters():
                weight.mul_(8)
        native.config.auto_map = {"AutoModelForMultimodalLM": "missing.Model"}
        native.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="16KB")))
        processor = tiny_processor()
        codec = LiquidCodecConfig(
            encoder_dim=16, encoder_conv_dim=8, stft_n_fft=16, stft_win_length=16,
            stft_hop_length=8, stft_frame_stack=2, n_q=2, quantizer_dim=8,
            fsq_levels=[2, 4], decoder_window=4,
        )
        processor.audio_tokenizer = LiquidCodecModel(codec).eval()
        processor.save(source)
        # The two speech inputs produce three and two encoder frames. Distinct
        # image/video patches and replayed speech codes occupy separate slots.
        values = {
            "input_ids": torch.tensor([[1, 50, 50, 50, 55, 51, 50, 50, 56, 56, 4]]),
            "input_features": torch.randn(2, 8, 17).half(),
            "feature_attention_mask": (torch.arange(17)[None] < torch.tensor([17, 9])[:, None]).long(),
            "audio_out_codes": torch.tensor([[1, 2]]),
            "pixel_values": torch.randn(4, 24).half(),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values_videos": torch.randn(8, 24).half(),
            "video_grid_thw": torch.tensor([[2, 2, 2]]),
        }
        save_file(values, root / "prompt.safetensors")


@torch.inference_mode()
def _worker(root, device, mode):
    torch.set_num_threads(1)
    packed = root / "packed"
    prompt = load_file(root / "prompt.safetensors", device=device)
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.liquid_codec import LiquidCodec

        model = load_checkpoint(packed, device=device, dtype=torch.float16)
        codec = LiquidCodec.load(src=packed, device=device)
        audio = codec.decode(torch.tensor([[[1, 2], [2, 1]]], device=device))
        assert audio.numel() > 0 and audio.isfinite().all()
        out = model(**prompt, use_cache=True)
        hidden = out.last_hidden_state
        depth = model.model.depth_decoder
        sampler = model.sample_audio_frame
        reference_codes = None
    else:
        from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

        model = GPTQModel.load(
            str(packed), placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH, attn=SDPAttn(),
        ).model.eval()
        out = model(**prompt, use_cache=True)
        hidden = model.model(**prompt, use_cache=False).last_hidden_state
        depth = model.model.depth_decoder
        # Score the two configured reveal passes in checkpoint order.
        reference_codes = torch.zeros((1, 2), device=device, dtype=torch.long)
        reference_mask = torch.ones_like(reference_codes, dtype=torch.bool)
        for book in range(2):
            reference_codes[:, book] = depth(hidden[:, -1], reference_codes, reference_mask)[:, book].argmax(-1)
            reference_mask[:, book] = False

    ids = prompt["input_ids"]
    next_token = ids.new_tensor([[12]])
    cached = model(input_ids=next_token, cache=out.cache, use_cache=True).logits
    mask = ids.new_tensor([[True, False]], dtype=torch.bool)
    results = {
        "audio_features": model.get_audio_features(prompt["input_features"], prompt["feature_attention_mask"]),
        "prefill": out.logits,
        "cached": cached,
        "depth": depth(hidden[:, -1], prompt["audio_out_codes"], mask),
        "codes": sampler(hidden[:, -1]) if reference_codes is None else reference_codes,
    }
    audio = results["audio_features"]
    assert audio.shape[0] == 5 and audio.abs().max() > 0 and not torch.equal(audio[:2], audio[3:])
    if mode == "standalone":
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()))
        engine.submit("media", ids[0].tolist(), processor_inputs=prompt, max_new_tokens=2)
        engine.submit("text", [1, 4, 5], max_new_tokens=2)
        events = []
        for _ in range(16):
            events.extend(engine.step())
        results["tokens"] = torch.tensor([value for request, value, _ in events if request == "media"])
        assert sum(req == "text" for req, _, _ in events) == 2
    else:
        results["tokens"] = model.generate(
            **prompt, generation_mode="text", max_new_tokens=2, do_sample=False, eos_token_id=None,
        ).sequences[0, -2:]
    save_file({name: value.cpu().contiguous() for name, value in results.items()}, root / f"{mode}.safetensors")


@pytest.mark.parametrize("fmt", ["convert", "convert_gptq_v2"], ids=["awq", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
def test_omni_packed_media_and_speech(tmp_path, device, fmt):
    from tests.test_standalone_llama import convert_sharded

    _create_source(tmp_path)
    convert_sharded(tmp_path / "source", tmp_path / "packed", fmt)
    for mode in ("standalone", "reference"):
        subprocess.run([sys.executable, "-m", "tests.test_standalone_lfm3_omni", str(tmp_path), device, mode],
                       check=True, timeout=180)
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for name in expected:
        discrete = name in {"codes", "tokens"}
        torch.testing.assert_close(actual[name], expected[name], atol=0 if discrete else 0.004,
                                   rtol=0 if discrete else 0.005)


def test_omni_checkpoint_inventory():
    import hashlib

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.lfm3_omni import StandaloneLfm3Omni

    config = json.loads((Path(__file__).parent / "fixtures/ports/lfm3_omni/checkpoint-config.json").read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True}
    with torch.device("meta"):
        model = StandaloneLfm3Omni(config)
    shapes, quantized = _source_shapes(model)
    del shapes["lm_head.weight"]
    export = {model.checkpoint_export_key(name): shape for name, shape in shapes.items()}
    assert len(export) == 665 and len(quantized) == 142
    assert all(name.startswith("model.language_model.layers.") for name in quantized)
    digest = hashlib.sha256(json.dumps(export, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "f5a9ed3546b0a226305b5ba99b3779ca7a00dc3429246187a29fa7cec3a823a7"


def test_omni_log_mel_batch_and_chunked_equivalence(tmp_path):
    from gptqmodel.models.ports.lfm3_omni.feature_extraction_lfm3_omni import Lfm3OmniFeatureExtractor
    from gptqmodel_torch.lfm3_waveform import Lfm3OmniWaveformProcessor

    wav = torch.sin(torch.arange(1247) * 0.03) * 0.25
    reference = Lfm3OmniFeatureExtractor()
    ref = reference([wav, wav[:171]], sampling_rate=16000, return_tensors="pt")
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "feature_extractor": {"feature_extractor_type": "Lfm3OmniFeatureExtractor"},
    }))
    standalone = Lfm3OmniWaveformProcessor.load(src=tmp_path)
    dense = standalone([wav, wav[:171]], sampling_rate=16000)
    torch.testing.assert_close(dense["input_features"], ref["input_features"], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(dense["feature_attention_mask"], ref["feature_attention_mask"])
    cache = oracle_cache = None
    emitted = 0
    for start, stop in ((0, 99), (99, 756), (756, 1247), (1247, 1247)):
        kwargs = {"sampling_rate": 16000, "is_final": start == stop}
        actual, cache = standalone.stream(wav[start:stop], cache=cache, **kwargs)
        expected, oracle_cache = reference.stream(wav[start:stop], cache=oracle_cache, **kwargs)
        torch.testing.assert_close(actual["input_features"], expected["input_features"], atol=2e-6, rtol=2e-6)
        emitted += actual["input_features"].size(-1)
    assert emitted == dense["input_features"].size(-1)
    with pytest.raises(ValueError, match="finalized"):
        standalone.stream(wav, cache=cache, sampling_rate=16000)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
