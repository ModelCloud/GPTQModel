# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released Apertus 1.5 layout, media code parity, and packed dispatch."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.apertus_media import StandaloneApertus1p5
from gptqmodel_torch.calibration import calibration_plan
from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import fp8_metadata, unpack_weights


def test_apertus15_release_inventory():
    path = Path(__file__).parent / "fixtures/ports/apertus_exaone_schema/apertus1p5.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True}
    with torch.device("meta"):
        model = StandaloneApertus1p5(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == 764 and len(projections) == 192
    assert projections == calibration_plan("apertus1p5").projection_keys(model)
    # Compare with the pinned inventory from before runtime norm normalization.
    shapes = {
        (key.replace(".post_attn_layernorm.", ".post_attention_layernorm.")
         if key.startswith("model.vision_tokenizer.") else key.replace(".input_layernorm.", ".attention_layernorm.")): shape
        for key, shape in shapes.items()
    }
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "84056502d3d4f64db5610ac6bace5fd79684fa5d186fed2f64331eabd2d09de5"


def _payload():
    text = torch.tensor([[4, 9, 2, 5]])
    ids = torch.cat((text, text.new_full((1, 6), 60), text.new_full((1, 3), 61), text[:, :2]), dim=1)
    image = torch.randn(1, 3, 6, 8)
    wave = torch.tensor([[[0.04, 0.82, -0.19, -0.55, 0.3, 99.0]]])
    options = {
        "pixel_values": image, "image_sizes": torch.tensor([[5, 7]]),
        "input_features": wave, "feature_attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]]),
    }
    return text, ids, options


@pytest.mark.parametrize("path", ["gemm", "fp8", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_apertus15_packed_media_codes_calibration_and_dispatch(tmp_path, path, device):
    from gptqmodel.models.definitions.apertus import Apertus1p5QModel
    from gptqmodel.models.ports.apertus.modeling_apertus1p5 import Apertus1p5ForConditionalGeneration
    from gptqmodel.weight_loader.translate import CheckpointTranslator
    from tests.test_apertus1p5_support import _tiny_apertus1p5_config

    config = _tiny_apertus1p5_config()
    config.text_config.output_vocab_size = 32
    config.architectures = ["Apertus1p5ForConditionalGeneration"]
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(342)
        reference = Apertus1p5ForConditionalGeneration(config).eval()
        # Nonzero learned codebook enables a feature-level check independent of the language head.
        reference.model.audio_tokenizer.quantizer.codebook.embed.normal_(std=0.15)
        text, ids, media = _payload()

    source, packed = tmp_path / "source", tmp_path / "packed"
    source.mkdir()
    aliases = Apertus1p5QModel.CHECKPOINT_MAP
    physical = {
        CheckpointTranslator.convert_checkpoint_key(name, aliases): value
        for name, value in reference.state_dict().items()
    }
    payload = config.to_dict()
    if path == "fp8":
        payload["quantization_config"] = fp8_metadata()
        for name, value in tuple(physical.items()):
            if name.startswith("model.language_model.layers.") and value.ndim == 2 and name.endswith(".weight"):
                scale = value.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448
                physical[name + "_scale"] = scale.bfloat16()
                physical[name] = (value / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        physical["model.audio_tokenizer.head.linear.weight"] = torch.ones(2, 3)
    (source / "config.json").write_text(json.dumps(payload))
    save_file(physical, source / "model.safetensors")
    fmt = "gemm" if path == "gemm" else "gptq_v2"
    rows = None if path != "calibrated" else iter((text, {"input_ids": ids, **media}))
    quantize_checkpoint(source, packed, checkpoint_format=fmt, group_size=16, calibration_data=rows,
                        desc_act=rows is not None)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(key.endswith(".qweight") for key in tensors) == 6
    if path == "fp8":
        synthesis_weight = tensors.pop("model.audio_tokenizer.head.linear.weight")
        assert torch.equal(synthesis_weight, torch.ones(2, 3))
    for name, value in reference.state_dict().items():
        if name.startswith(("model.vision_tokenizer.", "model.audio_tokenizer.")):
            torch.testing.assert_close(tensors[name], value, atol=0, rtol=0)
    reference.load_state_dict(unpack_weights(tensors, fmt, 16, torch.float32))
    reference.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    half = load_checkpoint(packed, device=device, dtype=torch.bfloat16)
    assert half.get_input_embeddings().weight.dtype == torch.bfloat16
    assert all(weight.dtype == torch.float32 for key, weight in half.state_dict().items()
               if key in half.keep_in_fp32)
    media = {key: value.to(device) for key, value in media.items()}
    text, ids = text.to(device), ids.to(device)
    alt = {**media, "pixel_values": -media["pixel_values"], "input_features": -media["input_features"]}
    expected = {}
    for key, prompt, options in (("first", ids, media), ("second", ids, alt), ("text", text, {})):
        if options:
            images = options["pixel_values"], options["image_sizes"]
            audio = options["input_features"], options["feature_attention_mask"]
            image_codes = reference.model.get_image_tokens(*images)
            audio_codes = reference.model.get_audio_tokens(*audio)
            for actual in (model, half):
                assert torch.equal(actual.get_image_tokens(*images), image_codes)
                assert torch.equal(actual.get_audio_tokens(*audio), audio_codes)
        want = reference(prompt, **options, use_cache=True)
        got = model(prompt, **options, use_cache=True)
        torch.testing.assert_close(got.logits, want.logits, atol=5e-6, rtol=5e-5)
        assert got.logits.size(-1) == 32
        expected[key] = []
        for _ in range(3):
            token = want.logits[:, -1:].argmax(dim=-1)
            expected[key].append(token.item())
            got = model(token, cache=got.cache, use_cache=True)
            want = reference(token, cache=want.cache, use_cache=True)
            torch.testing.assert_close(got.logits, want.logits, atol=5e-6, rtol=5e-5)

    batched = {key: torch.cat((value, alt[key])) for key, value in media.items()}
    rows = ids.repeat(2, 1)
    torch.testing.assert_close(model(rows, **batched).logits, reference(rows, **batched).logits, atol=5e-6, rtol=5e-5)
    rows[0, 4], rows[1, 0] = 4, 60
    with pytest.raises(ValueError, match="placeholder groups"):
        model(rows, **batched)
    with pytest.raises(ValueError, match="right-padded"):
        model(ids, **{**media, "feature_attention_mask": torch.tensor([[1, 0, 1, 1, 1, 1]])})

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("warm", text[0].tolist(), max_new_tokens=1)
    for _ in range(text.numel()):
        engine.step()
    assert len(engine._prefix) == 2
    engine.submit("first", ids[0].tolist(), processor_inputs=media, max_new_tokens=3)
    media["pixel_values"].zero_()
    engine.submit("second", ids[0].tolist(), processor_inputs=alt, max_new_tokens=3)
    engine.submit("text", text[0].tolist(), max_new_tokens=3)
    generated = {key: [] for key in expected}
    for step in range(8):
        for key, token, done in engine.step():
            generated[key].append(token)
            assert done == (len(generated[key]) == 3)
        if not step:
            first, second = (engine._active[key].pages for key in ("first", "second"))
            assert set(map(id, first)).isdisjoint(map(id, second))
    assert generated == expected
