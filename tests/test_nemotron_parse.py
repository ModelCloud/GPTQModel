# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA document parsing, image-conditioned calibration and checkpoint loading."""

import hashlib
import json

import numpy as np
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
from gptqmodel.models.definitions.nemotron_parse import NemotronParseQModel, checkpoint_key_for_load
from gptqmodel.models.ports.nemotron_parse.modeling import NemotronParseConfig, NemotronParseForConditionalGeneration
from gptqmodel.models.ports.nemotron_parse.processing import NemotronParseImageProcessor, NemotronParseProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.safe import safetensors_save_file
from tests.tiny_tokenizer import write_tiny_tokenizer


def tiny_config(tied=True):
    return NemotronParseConfig(
        vocab_size=128, d_model=32, decoder_layers=2, decoder_ffn_dim=64, decoder_attention_heads=4,
        tie_word_embeddings=tied,
        vision_config={"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                       "patch_size": 4, "max_img_size": 64, "num_cls_tokens": 4,
                       "num_registers": 4, "summary_idxs": [0, 1, 2]},
    )


@pytest.mark.parametrize("tied,rows,digest", [
    (True, 72256, "d510c01b2119b2652a5a2d0c36f59391dd37e95b2f3ddc2fa9a8ee9d697a45d8"),
    (False, 52352, "0c23e1b9a6ea5be624289b4bded9b05de23d0237975c40f5ab9e56eef948ba0f"),
])
def test_release_layout(tied, rows, digest):
    config = NemotronParseConfig(
        vocab_size=72256 if tied else 52329, tie_word_embeddings=tied,
        decoder={"vocab_size": rows, "d_model": 1024, "decoder_layers": 10,
                 "decoder_attention_heads": 16, "decoder_ffn_dim": 4096},
    )
    with torch.device("meta"):
        model = NemotronParseForConditionalGeneration(config)
    assert (model.lm_head.weight is model.decoder.token_embedding.weight) == tied
    inventory = {k: list(v.shape) for k, v in model.state_dict().items()}
    if tied:
        inventory.pop("lm_head.weight")
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == digest


def test_release_keys(tmp_path):
    cfg = tiny_config(False)
    cfg.save(tmp_path)
    state = NemotronParseForConditionalGeneration(cfg).state_dict()
    keys = [
        "encoder.model_encoder.radio_model.model.patch_generator.cls_token.token",
        "encoder.model_encoder.radio_model.model.blocks.0.attn.qkv.weight",
        "decoder.layers.0.encoder_attn.k_proj.weight", "decoder.layers.0.fc1.weight", "lm_head.weight",
    ]
    for i, key in enumerate(keys, 1):
        state[key] = state.pop(checkpoint_key_for_load(key)).fill_(i)
    safetensors_save_file(state, str(tmp_path / "model.safetensors"))
    loaded = NemotronParseQModel.loader.load(tmp_path)
    for i, key in enumerate(keys, 1):
        assert loaded.state_dict()[checkpoint_key_for_load(key)].eq(i).all()


@torch.no_grad()
def test_reference():
    ref = pytest.importorskip("transformers.models.nemotron_parse")
    size = {"height": 32, "width": 24}
    processor = NemotronParseImageProcessor(size=size)
    oracle = ref.NemotronParseImageProcessor(size=size)
    for h, w in [(45, 34), (39, 35), (30, 60), (9, 13), (500, 300)]:
        image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (h, w, 3), dtype=np.uint8))
        pixels = processor(images=image).pixel_values
        torch.testing.assert_close(pixels, oracle(images=image, return_tensors="pt").pixel_values)
    config = ref.NemotronParseConfig(
        text_config={"hidden_size": 32, "vocab_size": 128, "intermediate_size": 64,
                     "num_attention_heads": 4, "num_hidden_layers": 2},
        vision_config={"hidden_size": 32, "patch_size": 4, "max_img_size": 64, "num_hidden_layers": 2,
                       "num_attention_heads": 4, "decoder_hidden_size": 32, "patch_dim": 48},
    )
    reference = ref.NemotronParseForConditionalGeneration(config).eval()
    local = NemotronParseForConditionalGeneration(tiny_config()).eval()
    state = local.state_dict()
    for key, value in reference.state_dict().items():
        if "layer_scale" in key:
            assert value.eq(1).all()
            continue
        name = key.removeprefix("model.").replace("encoder.encoder.layer.", "encoder.layers.")
        name = name.replace("multi_modal_projector.", "").replace(".attention.", ".attn.")
        name = checkpoint_key_for_load(name.replace(".o_proj.", ".out."))
        if name.startswith("encoder.layers.") and name.split(".")[-2] in ("q", "k", "v"):
            prefix, proj, suffix = name.rsplit(".", 2)
            value.copy_(state[f"{prefix}.fused_qkv.{suffix}"].chunk(3)["qkv".index(proj)])
        else:
            value.copy_(state[name])
    inputs = {"pixel_values": pixels, "decoder_input_ids": torch.tensor([[2, 0, 4, 5]])}
    torch.testing.assert_close(local(**inputs).logits, reference(**inputs).logits)
    options = {"min_new_tokens": 3, "max_new_tokens": 4, "do_sample": False}
    assert torch.equal(local.generate(**inputs, **options), local.generate(**inputs, **options, use_cache=False))


@pytest.mark.parametrize("method,tied", [(GPTQConfig, True), (AWQConfig, False)])
def test_document_quantization(tmp_path, method, tied):
    model = NemotronParseForConditionalGeneration(tiny_config(tied)).eval()
    write_tiny_tokenizer(tmp_path, vocab_size=128)
    processor = NemotronParseProcessor(
        NemotronParseImageProcessor(size={"height": 32, "width": 24}), TokenizersBackend.load(tmp_path)
    )
    model.save(tmp_path)
    processor.save(tmp_path)
    data = processor(images=Image.new("RGB", (22, 30)), text="a b c " * 10)
    cfg = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapped = GPTQModel.load(str(tmp_path), quantization=cfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    wrapped.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(str(output))
    loaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert isinstance(loaded.processor, NemotronParseProcessor)
    assert (loaded.model.lm_head.weight is loaded.model.decoder.token_embedding.weight) == tied
    for layer in loaded.model.decoder.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    for key, value in model.encoder.state_dict().items():
        actual = loaded.model.encoder.state_dict()[key]
        assert torch.equal(actual, value.to(actual.dtype))
    logits = loaded.model(**data).logits
    assert torch.isfinite(logits).all()
    data.pixel_values.neg_()
    assert not torch.equal(logits, loaded.model(**data).logits)
    assert loaded.model.generate(**data, max_new_tokens=2).shape[1] > data.decoder_input_ids.shape[1]
