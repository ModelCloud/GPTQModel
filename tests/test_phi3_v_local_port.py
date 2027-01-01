# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-3 Vision release geometry and multimodal inference."""

import hashlib
import json

import pytest
import torch
from PIL import Image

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
from gptqmodel.models.definitions.phi3_v import Phi3VQModel, checkpoint_key_for_load
from gptqmodel.models.ports.phi3_v.modeling import Phi3VConfig, Phi3VForCausalLM
from gptqmodel.models.ports.phi3_v.processing import Phi3VImageProcessor, Phi3VProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


def tiny_config():
    return Phi3VConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, pad_token_id=0, eos_token_id=2,
        vision_config={"hidden_size": 16, "num_hidden_layers": 2, "intermediate_size": 32,
                           "num_attention_heads": 4, "image_size": 8, "patch_size": 2},
    )


def test_release_inventory():
    with torch.device("meta"):
        model = Phi3VForCausalLM(Phi3VConfig())
    inventory = {key: list(value.shape) for key, value in model.state_dict().items()}
    # Both Microsoft releases have the same 592 destinations after translation.
    assert len(inventory) == 592
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "a1dd51fb0a4213cac4f3c0204121e8dffdbedf146851a459d820242b6b40853a"
    )


@pytest.fixture
def sample(tmp_path):
    model = Phi3VForCausalLM(tiny_config()).eval()
    write_tiny_tokenizer(tmp_path, vocab_size=64)
    tokenizer = TokenizersBackend.load(tmp_path)
    processor = Phi3VProcessor(Phi3VImageProcessor(num_crops=2, image_size=8, patch_size=2), tokenizer)
    data = processor("a<|image_1|>b<|image_2|>c", [Image.new("RGB", (16, 8), "red"), Image.new("RGB", (8, 16))])
    return model, processor, data


@torch.no_grad()
def test_cached_decode_and_placeholder_validation(sample):
    model, processor, data = sample
    assert data.image_sizes.tolist() == [[8, 16], [16, 8]]
    assert (data.input_ids == -1).sum() == 17
    assert (data.input_ids == -2).sum() == 19
    before = data.input_ids.clone()
    cached = model.generate(**data, max_new_tokens=3, do_sample=False)
    plain = model.generate(**data, max_new_tokens=3, do_sample=False, use_cache=False)
    assert torch.equal(cached, plain)
    assert torch.equal(data.input_ids, before)
    with pytest.raises(ValueError, match="placeholder count"):
        model(**{**data, "input_ids": before.masked_fill(before == -2, 0)})
    with pytest.raises(ValueError, match="in order"):
        processor("<|image_2|>", Image.new("RGB", (8, 8)))


def test_published_vision_names(tmp_path):
    from safetensors.torch import save_file

    cfg = tiny_config()
    cfg.save(tmp_path)
    state = Phi3VForCausalLM(cfg).state_dict()
    keys = [
        "model.vision_embed_tokens.img_processor.vision_model.encoder.layers.0.self_attn.k_proj.weight",
        "model.vision_embed_tokens.img_projection.0.weight", "model.vision_embed_tokens.glb_GN",
        "model.layers.0.self_attn.qkv_proj.weight",
    ]
    for idx, key in enumerate(keys, 1):
        state[key] = state.pop(checkpoint_key_for_load(key)).fill_(idx)
    save_file(state, tmp_path / "model.safetensors")
    loaded = Phi3VQModel.loader.load(tmp_path)
    for idx, name in enumerate(("vision_tower.vision_model.encoder.layers.0.self_attn.k.weight",
                                "vision_tower.projector.0.weight", "vision_tower.image_separator",
                                "model.layers.0.self_attn.fused_qkv.weight"), 1):
        assert loaded.state_dict()[name].eq(idx).all()


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantized_vision_round_trip(sample, tmp_path, method):
    model, processor, data = sample
    model.save(tmp_path)
    processor.save(tmp_path)
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapped = GPTQModel.load(str(tmp_path), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    ids = torch.arange(1, 32)[None]
    wrapped.quantize(CalibrationConfig(
        dataset=[{"input_ids": ids, "attention_mask": torch.ones_like(ids)}], batch_size=1, min_length=1,
    ), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(str(output))
    loaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert isinstance(loaded.processor, Phi3VProcessor)
    assert loaded.processor.image_processor.image_size == 8
    assert hasattr(loaded.model.model.layers[0].self_attn.fused_qkv, "qweight")
    for key, tensor in model.vision_tower.state_dict().items():
        assert torch.equal(tensor.bfloat16(), loaded.model.vision_tower.state_dict()[key])
    assert torch.isfinite(loaded.model(**data).logits).all()
    assert loaded.model.generate(**data, max_new_tokens=1).shape[1] == data.input_ids.shape[1] + 1


@torch.no_grad()
def test_reference_logits(sample):
    reference = pytest.importorskip("transformers.models.phi3_v")
    model, processor, _ = sample
    config = reference.Phi3VConfig(
        text_config={"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                         "num_key_value_heads": 4, "intermediate_size": 64, "pad_token_id": 0, "eos_token_id": 2},
        vision_config={"hidden_size": 16, "num_hidden_layers": 2, "intermediate_size": 32,
                           "num_attention_heads": 4, "image_size": 8, "patch_size": 2},
        image_token_index=63,
    )
    oracle = reference.Phi3VForConditionalGeneration(config).eval()
    weights = model.state_dict()

    def local_weight(name):
        name = name.replace("model.vision_tower.", "model.vision_embed_tokens.img_processor.vision_model.")
        name = name.replace("model.language_model.", "model.")
        name = name.replace("model.multi_modal_projector.", "model.vision_embed_tokens.")
        name = name.replace(".linear_1.", ".img_projection.0.").replace(".linear_2.", ".img_projection.2.")
        return weights[checkpoint_key_for_load(name)]

    oracle.load_state_dict({k: local_weight(k).view_as(v) for k, v in oracle.state_dict().items()})
    ids = torch.tensor([[1, 3, 4]])
    torch.testing.assert_close(model(input_ids=ids).logits, oracle(input_ids=ids).logits)
    image = Image.frombytes("RGB", (16, 8), bytes(range(192)) * 2)
    data = processor("a<|image|>b", [image])
    expected = oracle(
        input_ids=data.input_ids.masked_fill(data.input_ids < 0, 63),
        pixel_values=data.pixel_values.flatten(0, 1),
        image_sizes=data.image_sizes // 8,
    )
    torch.testing.assert_close(model(**data).logits, expected.logits)
