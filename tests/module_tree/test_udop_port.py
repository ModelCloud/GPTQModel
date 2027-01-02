# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil

import pytest
import torch
from tokenicer.compat.tokenization.legacy_udop import UdopTokenizer

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    ModelConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.udop import UdopFeaturesQModel, UdopQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.udop.checkpoint import checkpoint_key, feature_checkpoint_key
from gptqmodel.models.ports.udop.configuration import UdopConfig
from gptqmodel.models.ports.udop.modeling import UdopForConditionalGeneration, UdopModel
from gptqmodel.models.ports.udop.processing import UdopImageProcessor, UdopProcessor


def _geometry():
    return {
        "d_model": 32, "d_kv": 8, "d_ff": 64, "num_heads": 4, "num_layers": 2, "num_decoder_layers": 1,
        "vocab_size": 32, "image_size": 8, "patch_size": 4, "max_2d_position_embeddings": 25,
        "decoder_start_token_id": 0, "dropout_rate": 0.0,
    }


@pytest.mark.parametrize("image_size", [224, 512])
def test_published_owners_and_decoder_plans(image_size):
    config = ModelConfig.build("udop", image_size=image_size)
    with torch.device("meta"):
        model = UdopForConditionalGeneration(config)
    assert model.encoder.patches_per_side == image_size // 16
    # The inventory predates the relative bias rename.
    shapes = {name.replace("relative_attn_bias", "relative_attention_bias"): list(value.shape) for name, value in model.state_dict().items()
              if name not in model.all_tied_weights_keys}
    assert len(shapes) == 517
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "d9b109ca5b9427172b23d6339c42a60d4a32878f6c312a24db83ddcc8aa5fdd0"
    plan = ModulePlan.from_tree(UdopQModel.module_tree)
    block = model.decoder.layers[0]
    assert sum(plan.find(name.rpartition(".")[0]).quantize for name in block.state_dict()) == 10
    assert model.lm_head.weight is model.get_input_embeddings().weight


@pytest.mark.parametrize("model_class, key_fn", [
    (UdopForConditionalGeneration, checkpoint_key),
    (UdopModel, feature_checkpoint_key),
])
@torch.no_grad()
def test_native_multimodal_forward_and_generation_match_reference(model_class, key_fn):
    transformers = pytest.importorskip("transformers")
    reference = getattr(transformers, model_class.__name__)(
        transformers.UdopConfig(**_geometry(), attn_implementation="eager"),
    ).eval()
    native = model_class(UdopConfig(**_geometry(), attn_implementation="eager")).eval()
    state = {key_fn(key): value for key, value in reference.state_dict().items()
             if model_class is UdopModel or not key.startswith("decoder.embed_patches.")}
    native.load_state_dict(state, strict=True)

    ids = torch.tensor([[5, 6, 7, 1], [9, 10, 1, 0]])
    bbox = torch.tensor([
        [[0, 0, 0, 0], [0.1, 0.5, 0.3, 0.7], [0.5, 0.1, 0.8, 0.3], [1, 1, 1, 1]],
        [[0, 0, 0, 0], [0.6, 0.6, 0.9, 0.9], [1, 1, 1, 1], [0, 0, 0, 0]],
    ])
    pixels = torch.arange(2 * 3 * 8 * 8).view(2, 3, 8, 8).float() * 0.002
    batch = {"input_ids": ids, "bbox": bbox, "pixel_values": pixels, "attention_mask": ids.ne(0).long()}
    encoded = native.encoder(**batch)
    assert encoded.attention_mask.tolist() == [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0]]
    decoder = torch.tensor([[0, 8, 11], [0, 15, 19]])
    expected = reference(**batch, decoder_input_ids=decoder)
    actual = native(**batch, decoder_input_ids=decoder)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state, atol=3e-6, rtol=3e-6)
    if model_class is UdopModel:
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=3e-6, rtol=3e-6)
        reused = native(encoder_outputs=encoded, decoder_input_ids=decoder, use_cache=False)
        torch.testing.assert_close(reused.last_hidden_state, actual.last_hidden_state)
        return
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-6)
    for beams in (1, 2):
        kwargs = {"num_beams": beams, "max_new_tokens": 3}
        generated = native.generate(**batch, use_cache=True, **kwargs)
        torch.testing.assert_close(generated, native.generate(**batch, use_cache=False, **kwargs))
        torch.testing.assert_close(generated, reference.generate(**batch, use_cache=True, **kwargs))


def _save_processor(path, *, selected=False):
    pieces = ["<pad>", "</s>", "<unk>", "▁", "▁what", "▁total", "▁due", "▁four", "te", "en"]
    if selected:
        pieces[5], pieces[6] = pieces[6], pieces[5]
    tokenizer = UdopTokenizer(vocab=[(piece, -float(index)) for index, piece in enumerate(pieces)])
    image_size = 8 if selected else 12
    UdopProcessor(UdopImageProcessor(size={"height": image_size, "width": image_size}, apply_ocr=False), tokenizer).save(path)


@pytest.fixture
def checkpoint(tmp_path, request):
    model_class = getattr(request, "param", UdopForConditionalGeneration)
    root = tmp_path / "udop"
    with torch.random.fork_rng():
        torch.manual_seed(71)
        model = model_class(UdopConfig(**_geometry(), architectures=[model_class.__name__])).eval()
    names = {
        "encoder.token_embedding.weight": "shared.weight",
        "decoder.patch_embedding.weight": "decoder.embed_patches.proj.weight",
        "decoder.patch_embedding.bias": "decoder.embed_patches.proj.bias",
        "encoder.layout_bias.sequence.weight": "encoder.relative_bias.biases.0.relative_attention_bias.weight",
        "decoder.layout_bias.sequence.weight": "decoder.relative_bias.biases.0.relative_attention_bias.weight",
        "encoder.patch_embedding.weight": "patch_embed.proj.weight",
        "encoder.patch_embedding.bias": "patch_embed.proj.bias",
        "encoder.layout_bias.horizontal.weight": "encoder.relative_bias.biases.1.relative_attention_bias.weight",
        "decoder.layout_bias.vertical.weight": "decoder.relative_bias.biases.2.relative_attention_bias.weight",
        "encoder.layers.0.self_attn.relative_attn_bias.weight": (
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        ),
    }
    weights = {names.get(key, key): value for key, value in model.state_dict().items()
               if key not in model.all_tied_weights_keys}
    model.save(root, state_dict=weights)
    config_path = root / "config.json"
    payload = json.loads(config_path.read_text())
    payload["auto_map"] = {"AutoModelForImageTextToText": "unavailable.RunRemoteCode"}
    config_path.write_text(json.dumps(payload))
    _save_processor(root)
    return root, model


def _page_arguments():
    return {
        "images": torch.arange(3 * 11 * 15).view(3, 11, 15).to(torch.uint8),
        "text": "what", "text_pair": ["total", "fourteen"], "boxes": [[30, 59, 167, 200], [600, 690, 800, 900]],
    }


def test_nested_assets_and_tokenicer_document_alignment(checkpoint, tmp_path):
    source, _ = checkpoint
    root = shutil.copytree(source, tmp_path / "repository")
    subfolder = "variants/selected"
    selected = shutil.copytree(source, root / subfolder)
    _save_processor(selected, selected=True)
    options = {"revision": "fixture-revision", "auth": "fixture-token", "local_files_only": True}
    direct = UdopQModel.loader.load_processor(selected, **options)
    nested = GPTQModel.load(root, hub=HubConfig(subfolder=subfolder, revision=options["revision"], offline=True), auth=options["auth"], placement=PlacementConfig(device="cpu"))
    root_processor = UdopQModel.loader.load_processor(root, **options)
    batch = _page_arguments()
    actual = nested.processor(**batch)
    original = root_processor(**batch)
    torch.testing.assert_close(dict(actual), dict(direct(**batch)), atol=0, rtol=0)
    assert actual.pixel_values.shape[-2:] == (8, 8)
    assert original.pixel_values.shape[-2:] == (12, 12)
    assert actual.input_ids.tolist() == [[4, 1, 6, 7, 8, 9, 1]]
    assert original.input_ids.tolist() == [[4, 1, 5, 7, 8, 9, 1]]
    assert actual.bbox[0, 3:6].tolist() == [batch["boxes"][1]] * 3


def test_image_ocr_uses_tokenicer_alignment(checkpoint, monkeypatch):
    path, _ = checkpoint
    processor = UdopQModel.loader.load_processor(path)
    arguments = _page_arguments()
    words, boxes = arguments["text_pair"], arguments["boxes"]
    monkeypatch.setattr(
        "gptqmodel.models.ports.udop.processing._ocr_words",
        lambda image, language: (words, boxes),
    )
    explicit = processor(**arguments)
    ocr = processor(arguments["images"], arguments["text"], apply_ocr=True)
    torch.testing.assert_close(dict(explicit), dict(ocr), atol=0, rtol=0)


@pytest.mark.parametrize("checkpoint", [UdopForConditionalGeneration, UdopModel], indirect=True)
@pytest.mark.parametrize("quantize", [GPTQConfig, AWQConfig])
def test_published_checkpoint_owners_after_quantization(checkpoint, tmp_path, quantize):
    source, dense = checkpoint
    from gptqmodel import OffloadConfig

    quant = quantize(bits=4, group_size=32, fallback=None, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(source, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    arguments = _page_arguments()
    arguments["images_kwargs"] = {"size": {"width": 8, "height": 8}}
    row = dict(wrapper.processor(**arguments))
    target = wrapper.processor(text_target=["fourteen"]).input_ids
    row["decoder_input_ids"] = wrapper.model.prepare_decoder_input_ids_from_labels(target)
    row["decoder_attention_mask"] = torch.ones_like(row["decoder_input_ids"])
    wrapper.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(dest)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert sum(hasattr(module, "qweight") for module in packed.model.modules()) == 10
    for name in ("encoder.patch_embedding.weight", "encoder.patch_embedding.bias",
                 "encoder.layout_bias.horizontal.weight", "decoder.layout_bias.vertical.weight"):
        torch.testing.assert_close(packed.model.get_parameter(name), dense.get_parameter(name).bfloat16(), atol=0, rtol=0)
    if isinstance(dense, UdopModel):
        assert isinstance(packed, UdopFeaturesQModel)
        for name in ("encoder.layout_bias.sequence.weight", "decoder.layout_bias.sequence.weight",
                     "decoder.patch_embedding.weight", "decoder.patch_embedding.bias"):
            torch.testing.assert_close(packed.model.get_parameter(name), dense.get_parameter(name).bfloat16(), atol=0, rtol=0)
        with torch.inference_mode():
            before = wrapper.model(**row, use_cache=False)
            after = packed.model(**row, use_cache=False)
        assert after.last_hidden_state.shape == (*target.shape, 32)
        torch.testing.assert_close(after, before, atol=0, rtol=0)
        return
    assert packed.model.lm_head.weight is packed.model.get_input_embeddings().weight
    assert packed.generate(**packed.processor(**arguments), max_new_tokens=2).shape[0] == 1


@pytest.mark.parametrize("missing", ["bias", "weight"])
def test_partial_patch_checkpoint_keeps_the_provided_tensor(checkpoint, missing):
    from safetensors.torch import load_file, save_file

    root, _ = checkpoint
    file = root / "model.safetensors"
    state = load_file(file)
    state.pop(f"patch_embed.proj.{missing}")
    provided = "bias" if missing == "weight" else "weight"
    sentinel = torch.full_like(state[f"patch_embed.proj.{provided}"], 0.625)
    state[f"patch_embed.proj.{provided}"] = sentinel
    save_file(state, file, metadata={"format": "pt"})
    loaded = UdopQModel.loader.load(root, local_files_only=True)
    patch = loaded.encoder.patch_embedding
    torch.testing.assert_close(patch.get_parameter(provided), sentinel, atol=0, rtol=0)
    assert patch.get_parameter(missing).isfinite().all()
    if missing == "bias":
        assert torch.count_nonzero(patch.bias) == 0
    else:
        assert torch.count_nonzero(patch.weight) > 0


def test_udop_feature_plan():
    with torch.device("meta"):
        model = UdopModel(UdopConfig(image_size=512))
    assert len(model.state_dict()) == 521
    assert not hasattr(model, "lm_head")
    plan = ModulePlan.from_tree(UdopFeaturesQModel.module_tree)
    for block in model.decoder.layers:
        assert sum(plan.find(name.rpartition(".")[0]).quantize for name in block.state_dict()) == 10


@torch.inference_mode()
def test_udop_bfloat16_page_edge():
    geometry = dict(_geometry(), max_2d_position_embeddings=1024)
    encoder = UdopModel(UdopConfig(**geometry)).eval().bfloat16().encoder
    ids = torch.tensor([[5, 1]])
    boxes = torch.tensor([[[0.25, 0.5, 0.75, 1.0], [1., 1., 1., 1.]]])
    expected = encoder(input_ids=ids, bbox=boxes)
    actual = encoder(input_ids=ids, bbox=boxes.bfloat16())
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
