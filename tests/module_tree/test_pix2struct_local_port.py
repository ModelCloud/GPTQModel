# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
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
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.pix2struct import Pix2StructQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeProcessor
from gptqmodel.models.ports.pix2struct.checkpoint import checkpoint_key
from gptqmodel.models.ports.pix2struct.configuration import Pix2StructConfig
from gptqmodel.models.ports.pix2struct.modeling import Pix2StructForConditionalGeneration
from gptqmodel.models.ports.pix2struct.processing import Pix2StructImageProcessor, Pix2StructProcessor
from tests.tiny_tokenizer import write_tiny_tokenizer


def _settings():
    return {
        "attn_implementation": "eager",
        "vision_config": {
            "hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2, "d_kv": 8, "d_ff": 48,
            "patch_embed_hidden_size": 18, "seq_len": 320, "dropout_rate": 0.02, "attention_dropout": 0.04,
        },
        "text_config": {
            "hidden_size": 32, "num_heads": 4, "num_layers": 2, "d_kv": 8, "d_ff": 48,
            "vocab_size": 64, "dropout_rate": 0.03, "use_cache": True,
        },
    }


def _image():
    return torch.arange(3 * 17 * 29).reshape(3, 17, 29).remainder(173).to(torch.uint8)


def _processor_options(**options):
    return {"patch_size": {"height": 2, "width": 3}, "max_patches": 23, **options}


def test_released_tensor_inventory_and_quantization_plan():
    config = ModelConfig.build("pix2struct")
    with torch.device("meta"):
        model = Pix2StructForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 285
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "5b9a459a70077eb05953512c44e4c6252fa78d98bd12ae108785857042233563"
    )
    plan = ModulePlan.from_tree(Pix2StructQModel.module_tree)
    layer = model.decoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    dense = {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm", "self_attn.relative_attention_bias"}
    packed = {
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
        "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.out", "mlp.gate", "mlp.up", "mlp.down",
    }
    assert owners == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize and "!" in plan.find(name).flags for name in dense)
    assert plan.find("self_attn.q.extension") is None
    assert not Pix2StructQModel.awq_fold_declarations(None, layer)


@torch.no_grad()
def test_independent_model_parity_and_cache():
    transformers = pytest.importorskip("transformers")
    settings = _settings()
    with torch.random.fork_rng():
        torch.manual_seed(1065)
        ref = transformers.Pix2StructForConditionalGeneration(transformers.Pix2StructConfig(**settings)).eval()
    model = Pix2StructForConditionalGeneration(Pix2StructConfig(**settings)).eval()
    assert model.encoder.layers[0].self_attn.attention_dropout == 0.04
    assert model.encoder.layers[0].mlp.dropout.p == 0.02
    assert model.decoder.layers[0].self_attn.attention_dropout == 0.03
    native_weights = {checkpoint_key(name): value for name, value in ref.state_dict().items()}
    model.load_state_dict(native_weights, strict=True)
    processor = Pix2StructImageProcessor(**_processor_options())
    inputs = processor([_image(), _image().transpose(-2, -1)])
    labels = torch.tensor([[5, 6, 9, 1], [9, 0, 1, -100]])
    expected = ref(**inputs, labels=labels, use_cache=False, output_attentions=True, output_hidden_states=True)
    actual = model(**inputs, labels=labels, use_cache=False, output_attentions=True, output_hidden_states=True)
    for name in ("logits", "loss", "encoder_last_hidden_state", "encoder_attentions", "decoder_attentions",
                 "cross_attentions", "encoder_hidden_states", "decoder_hidden_states"):
        torch.testing.assert_close(actual[name], expected[name])
    ids = model.prepare_decoder_input_ids_from_labels(labels)
    prefix = model(**inputs, decoder_input_ids=ids[:, :-1], use_cache=True)
    tail = model(**inputs, decoder_input_ids=ids[:, -1:], cache=prefix.cache, use_cache=True)
    uncached = model(**inputs, decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(tail.logits, uncached.logits[:, -1:])
    assert prefix.cache.get_seq_length() == ids.shape[1]
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    torch.testing.assert_close(model.generate(**inputs, max_new_tokens=4, use_cache=True),
                               model.generate(**inputs, max_new_tokens=4, use_cache=False))


@pytest.mark.parametrize("is_vqa", (False, True))
def test_patch_processor_matches_torchvision_reference(is_vqa):
    ref = pytest.importorskip("transformers").Pix2StructImageProcessor(**_processor_options(is_vqa=is_vqa))
    proc = Pix2StructImageProcessor(**_processor_options(is_vqa=is_vqa))
    images = [_image(), _image().transpose(-2, -1)]
    options = {}
    if is_vqa:
        font = pytest.importorskip("PIL.ImageFont").load_default()
        font_bytes = font.path.getvalue()
        options = {"header_text": ["What is the date?", "Which section contains the total?"], "font_bytes": font_bytes}
        with pytest.raises(ValueError, match="one question per image"):
            proc(images, header_text=["Too few"])
        rendered = [ref.render_header(image, question, font_bytes=font_bytes)
                    for image, question in zip(images, options["header_text"], strict=True)]
        expected = ref(rendered, is_vqa=False, return_tensors="pt")
    else:
        expected = ref(images, return_tensors="pt")
    actual = proc(images, **options)
    torch.testing.assert_close(actual.flattened_patches, expected.flattened_patches, atol=0, rtol=0)
    torch.testing.assert_close(actual.attention_mask.float(), expected.attention_mask, atol=0, rtol=0)
    assert actual.attention_mask.sum() < 2 * 23
    assert (actual.flattened_patches[:, 0, :2] == 1).all()
    assert not actual.flattened_patches[~actual.attention_mask].any()


@pytest.fixture
def checkpoint(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["A red box.", "A printed answer."])
    Pix2StructImageProcessor(**_processor_options()).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(562)
        model = Pix2StructForConditionalGeneration(Pix2StructConfig(**_settings())).eval()
    state = dict(model.state_dict())
    for native, released in {
        "encoder.patch_embedding.row_embedding.weight": "encoder.embeddings.row_embedder.weight",
        "decoder.layers.0.cross_attn.q.weight": "decoder.layer.0.encoder_decoder_attention.attention.query.weight",
        "decoder.token_embedding.weight": "decoder.embed_tokens.weight",
        "lm_head.weight": "decoder.lm_head.weight",
    }.items():
        state[released] = state.pop(native)
    model.save(tmp_path, state_dict=state)
    return model


@pytest.mark.parametrize("method", (GPTQConfig, AWQConfig))
def test_packed_round_trip_preserves_patch_coordinates(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model.processor) is Pix2StructProcessor
    assert model.processor.tokenizer.encode("A red box.") == model.tokenizer.encode("A red box.")
    batch = model.processor(images=_image())
    batch.flattened_patches[:, 0, 0] = 257
    batch["labels"] = torch.tensor([[5, 7, 8, 1]])
    observed = []

    def record_coordinates(_module, args):
        observed.append(args[0][:, 0].tolist())

    embedding = model.model.encoder.patch_embedding.row_embedding
    with embedding.register_forward_pre_hook(record_coordinates):
        model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    assert observed == [[257]]
    destination = tmp_path / "packed"
    model.save(destination)
    loaded = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert sum(hasattr(module, "qweight") for module in loaded.model.decoder.modules()) == 22
    for name, tensor in loaded.model.encoder.state_dict().items():
        torch.testing.assert_close(tensor, checkpoint.encoder.state_dict()[name].to(tensor), atol=0, rtol=0)
    with torch.no_grad():
        assert loaded.model(**batch, use_cache=False).logits.isfinite().all()
        ids = loaded.generate(**loaded.processor(images=_image()), max_new_tokens=3, use_cache=True)
    assert ids.shape[0] == 1 and ids.shape[-1] > 1
    assert len(loaded.processor.batch_decode(ids)) == 1
    standalone = NativeProcessor.load(destination, local_files_only=True)
    assert isinstance(standalone, Pix2StructProcessor) and standalone.local_files_only
    torch.testing.assert_close(dict(standalone(images=_image())), dict(loaded.processor(images=_image())))


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_implicit_patch_padding_matches_trimmed_source_and_generation(backend):
    options = _settings()
    options["attn_implementation"] = backend
    model = Pix2StructForConditionalGeneration(Pix2StructConfig(**options)).eval()
    patches = torch.randn(1, 11, 20)
    patches[..., 0] = torch.arange(1, 12)
    patches[..., 1] = 1
    patches[:, 7:] = 0
    mask = patches[..., 0].ne(0)
    ids = torch.tensor([[0, 5, 6, 7]])
    expected = model(flattened_patches=patches[:, :7], decoder_input_ids=ids, use_cache=False)
    actual = model(flattened_patches=patches, decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits)
    options = {"max_new_tokens": 3, "min_new_tokens": 3, "output_logits": True, "return_dict_in_generate": True}
    explicit = model.generate(flattened_patches=patches, attention_mask=mask, use_cache=False, **options)
    inferred = model.generate(flattened_patches=patches, use_cache=True, **options)
    torch.testing.assert_close(inferred.logits, explicit.logits)
    # Explicit masks can also hide valid patches.
    mask[:, 6] = False
    masked = model(flattened_patches=patches, attention_mask=mask, decoder_input_ids=ids, use_cache=False)
    trimmed = model(flattened_patches=patches[:, :6], decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(masked.logits, trimmed.logits)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_patch_and_cross_attention_broadcast_padding(backend):
    options = _settings()
    options["attn_implementation"] = backend
    model = Pix2StructForConditionalGeneration(Pix2StructConfig(**options)).eval()
    patches = torch.ones(2, 13, 20)
    patches[1, 9:] = 0
    ids = torch.tensor([[0, 4, 6], [0, 5, 9]])
    shapes = []

    def record(module, args, kwargs):
        shapes.append(kwargs["attention_mask"].shape)

    modules = (model.encoder.layers[0].self_attn, model.decoder.layers[0].cross_attn)
    hooks = [module.register_forward_pre_hook(record, with_kwargs=True) for module in modules]
    try:
        model(flattened_patches=patches, attention_mask=patches[..., 0].ne(0), decoder_input_ids=ids)
    finally:
        for hook in hooks:
            hook.remove()
    assert shapes == [(2, 1, 1, 13), (2, 1, 1, 13)]


@torch.no_grad()
def test_decoder_causality_does_not_hide_valid_patches():
    options = _settings()
    options["attn_implementation"] = "sdpa"
    model = Pix2StructForConditionalGeneration(Pix2StructConfig(**options)).eval()
    patches = torch.randn(1, 7, 20)
    patches[..., 0] = torch.arange(1, 8)
    patches[..., 1] = 1
    inputs = {"flattened_patches": patches, "decoder_input_ids": torch.tensor([[0, 5, 6, 7]]), "use_cache": False}
    dense = model(**inputs)
    actual = model(**inputs, is_causal=True)
    torch.testing.assert_close(actual.encoder_last_hidden_state, dense.encoder_last_hidden_state)
    torch.testing.assert_close(actual.logits, dense.logits)
    replay = model(encoder_outputs=(dense.encoder_last_hidden_state,), decoder_input_ids=inputs["decoder_input_ids"],
                   use_cache=False, is_causal=True)
    torch.testing.assert_close(replay.logits, dense.logits)
