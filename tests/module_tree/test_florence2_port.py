# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.florence2 import Florence2FeaturesQModel, Florence2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.florence2 import Florence2Config, Florence2ForConditionalGeneration, Florence2Model
from gptqmodel.models.ports.florence2.checkpoint import checkpoint_key
from gptqmodel.models.ports.florence2.processing import Florence2ImageProcessor, Florence2Processor
from gptqmodel.models.ports.runtime import TokenizersBackend


def _settings():
    return {
        "image_token_id": 4,
        "text_config": {
            "model_type": "bart", "d_model": 32, "vocab_size": 40, "encoder_layers": 1, "decoder_layers": 1,
            "encoder_attention_heads": 4, "decoder_attention_heads": 4, "encoder_ffn_dim": 64, "decoder_ffn_dim": 64,
            "max_position_embeddings": 100,
        },
        "vision_config": {
            "model_type": "florence_vision", "embed_dim": [32, 32], "num_heads": [4, 4], "num_groups": [2, 4],
            "depths": [1, 1], "patch_size": [3, 3], "patch_stride": [2, 2], "patch_padding": [1, 1],
            "patch_prenorm": [False, True], "window_size": 3, "projection_dim": 32,
        },
    }


@pytest.mark.parametrize("model_cls, definition", [(Florence2Model, Florence2FeaturesQModel), (Florence2ForConditionalGeneration, Florence2QModel)])
def test_released_base_tensor_inventory(model_cls, definition):
    with torch.device("meta"):
        model = model_cls(Florence2Config(
            image_token_id=51289, text_config={
                "model_type": "bart", "d_model": 768, "vocab_size": 51328, "encoder_layers": 6,
                "decoder_layers": 6, "encoder_attention_heads": 12, "decoder_attention_heads": 12,
                "encoder_ffn_dim": 3072, "decoder_ffn_dim": 3072,
            },
        ))
    # Preserve the original inventory spelling for the pinned digest.
    tensors = {
        name.replace(".attn_conv.", ".attention_conv.").replace(".self_attn.fused_qkv.", ".self_attn.qkv."): list(value.shape)
        for name, value in model.state_dict().items() if name not in model.all_tied_weights_keys
    }
    assert len(tensors) == 665
    digest = hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "b5c7d35583f700b06e78ec8c477fb365a73f58f41140b27711a56d5f0df359a0"
    plan = ModulePlan.from_tree(definition.module_tree)
    owners = {name.rpartition(".")[0] for name in model.model.language_model.decoder.layers[0].state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 10
    shared = model.model.language_model.shared.weight
    if model_cls is Florence2Model:
        assert not hasattr(model, "lm_head")
    else:
        assert shared is model.lm_head.weight
    assert shared is model.model.language_model.decoder.token_embedding.weight
    assert shared is model.model.language_model.encoder.token_embedding.weight


@torch.no_grad()
@pytest.mark.parametrize("model_cls", [Florence2Model, Florence2ForConditionalGeneration])
def test_native_logits_image_features_and_cached_generation_match_reference(model_cls):
    transformers = pytest.importorskip("transformers")
    reference_config = transformers.Florence2Config(**_settings(), attn_implementation="eager")
    native_config = Florence2Config(**_settings(), attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(32)
        reference = getattr(transformers, model_cls.__name__)(reference_config).eval()
        native = model_cls(native_config).eval()
    native.load_state_dict({checkpoint_key(name): tensor for name, tensor in reference.state_dict().items()}, strict=True)
    pixels = torch.arange(2 * 3 * 13 * 17, dtype=torch.float32).reshape(2, 3, 13, 17).div(1000)
    inputs = torch.tensor([[4] * 21 + [0, 12, 2, 1], [4] * 21 + [0, 16, 15, 2]])
    decoder = torch.tensor([[2, 0, 30], [2, 0, 22]])
    native_image = native.get_image_features(pixels).pooler_output
    external_image = reference.get_image_features(pixels).pooler_output
    torch.testing.assert_close(native_image, external_image, atol=3e-6, rtol=3e-6)
    batch = {"input_ids": inputs, "pixel_values": pixels, "attention_mask": inputs.ne(1).long()}
    actual = native(**batch, decoder_input_ids=decoder, use_cache=False)
    expected = reference(**batch, decoder_input_ids=decoder, use_cache=False)
    if model_cls is Florence2Model:
        for key in ("last_hidden_state", "encoder_last_hidden_state"):
            torch.testing.assert_close(actual[key], expected[key], atol=3e-6, rtol=3e-6)
        assert native(**batch, use_cache=False).last_hidden_state.shape == (2, 1, 32)
        return
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-6)
    greedy = native.generate(**batch, max_new_tokens=4, num_beams=1, use_cache=True)
    torch.testing.assert_close(greedy, native.generate(**batch, max_new_tokens=4, num_beams=1, use_cache=False))
    torch.testing.assert_close(greedy, reference.generate(**batch, max_new_tokens=4, num_beams=1, use_cache=True))


@pytest.fixture
def source(tmp_path, request):
    root = tmp_path / "source"
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<image>", "What", "does", "the", "image", "describe?", "parrot", "<probe>"]
    graph = Tokenizer(models.WordLevel(dict(zip(tokens, range(len(tokens)), strict=True)), unk_token="<unk>"))
    graph.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    graph.add_special_tokens(tokens[:5])
    tokenizer = TokenizersBackend(tokenizer_object=graph, bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    image_processor = Florence2ImageProcessor(size={"height": 16, "width": 20})
    processor = Florence2Processor(image_processor, tokenizer, image_token_id=4, patch_geometry=((3, 2, 1), (3, 2, 1)))
    with torch.random.fork_rng():
        torch.manual_seed(162)
        model = getattr(request, "param", Florence2ForConditionalGeneration)(Florence2Config(**_settings())).eval()
    names = {
        "model.vision_tower.patch_projections.0.proj.weight": "model.vision_tower.convs.0.conv.weight",
        "model.vision_tower.stages.0.0.1.self_attn.fused_qkv.weight": "model.vision_tower.blocks.0.0.channel_block.channel_attn.qkv.weight",
        "model.language_model.decoder.layers.0.cross_attn.k.weight": "model.language_model.decoder.layers.0.encoder_attn.k_proj.weight",
    }
    assert names.keys() <= model.state_dict().keys()
    weights = {names.get(name, name): value for name, value in model.state_dict().items()
               if name not in model.all_tied_weights_keys}
    model.save(root, state_dict=weights)
    processor.save(root)
    return root, model


def test_nested_processor_resolves_selected_image_and_tokenizer(source, tmp_path):
    source_root, _ = source
    root = shutil.copytree(source_root, tmp_path / "repo")
    folder = "variants/receipt"
    selected = shutil.copytree(source_root, root / folder)
    asset = selected / "tokenizer.json"
    content = json.loads(asset.read_text())
    content["model"]["vocab"]["parrot"] = 12
    asset.write_text(json.dumps(content))
    asset = selected / "preprocessor_config.json"
    content = json.loads(asset.read_text())
    content["size"]["width"] = 24
    asset.write_text(json.dumps(content))
    options = {"revision": "fixture", "auth": "fixture-token", "local_files_only": True}
    direct = Florence2QModel.loader.load_processor(selected, **options)
    model = GPTQModel.load(root, hub=HubConfig(subfolder=folder, revision=options["revision"], offline=True), auth=options["auth"], placement=PlacementConfig(device="cpu"))
    image = torch.arange(3 * 11 * 15).remainder(256).reshape(3, 11, 15).to(torch.uint8)
    actual = model.processor(images=image, text="parrot")
    root_batch = Florence2QModel.loader.load_processor(root, **options)(images=image, text="parrot")
    torch.testing.assert_close(dict(actual), dict(direct(images=image, text="parrot")), rtol=0, atol=0)
    assert actual.pixel_values.shape[-1] == 24
    assert actual.input_ids[0, -2] == 12
    assert root_batch.pixel_values.shape[-1] == 20
    assert root_batch.input_ids[0, -2] == 10


@pytest.mark.parametrize("source", [Florence2Model, Florence2ForConditionalGeneration], indirect=True)
@pytest.mark.parametrize("config_class", [GPTQConfig, AWQConfig])
def test_released_key_aliases_quantize_save_reload(source, tmp_path, config_class):
    root, dense = source
    quant = config_class(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(root, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    image = torch.arange(3 * 16 * 20).remainder(256).reshape(3, 16, 20).to(torch.uint8)
    row = dict(wrapper.processor(images=image, text="<CAPTION>"))
    if config_class is GPTQConfig or type(dense) is Florence2Model:
        row["decoder_input_ids"] = torch.tensor([[2, 0, 10]])
    else:
        row["labels"] = torch.tensor([[0, 10, 2]])
    wrapper.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapper.save(dst)
    reloaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    assert sum(hasattr(module, "qweight") for module in reloaded.model.modules()) == 10
    expected = dense.model.vision_tower.patch_projections[0].proj.weight.bfloat16()
    torch.testing.assert_close(reloaded.model.model.vision_tower.patch_projections[0].proj.weight, expected, rtol=0, atol=0)
    if type(dense) is Florence2Model:
        assert type(reloaded.model) is Florence2Model
        assert reloaded.model.get_input_embeddings().weight is reloaded.model.get_decoder().token_embedding.weight
        with torch.inference_mode():
            torch.testing.assert_close(reloaded(**row, use_cache=False).last_hidden_state,
                                       wrapper(**row, use_cache=False).last_hidden_state, atol=0, rtol=0)
        return
    assert reloaded.model.lm_head.weight is reloaded.model.get_input_embeddings().weight
    generated = reloaded.generate(**reloaded.processor(images=image, text="<CAPTION>"), max_new_tokens=3)
    assert generated.shape[0] == 1


def test_location_postprocessing_uses_the_original_image_dimensions(source):
    root, _ = source
    processor = Florence2QModel.loader.load_processor(root, local_files_only=True)
    result = processor.post_process_generation(
        "</s><s>parrot<loc_100><loc_200><loc_980><loc_990></s>", task="<OD>", image_size=(1024, 768),
    )
    assert result == {"<OD>": {"bboxes": [[102, 153, 1004, 760]], "labels": ["parrot"]}}


@torch.no_grad()
def test_florence_encoder_keeps_full_image_context_with_decoder_causality():
    model = Florence2ForConditionalGeneration(Florence2Config(**_settings(), attn_implementation="sdpa")).eval()
    pixels = torch.randn(2, 3, 13, 17)
    ids = torch.tensor([[4] * 21 + [0, 12, 2], [4] * 21 + [0, 16, 2]])
    decoder = torch.tensor([[2, 0, 30], [2, 0, 22]])
    inputs = {"input_ids": ids, "pixel_values": pixels, "use_cache": False}
    full = model(**inputs, decoder_input_ids=decoder)
    causal = model(**inputs, decoder_input_ids=decoder, is_causal=True)
    torch.testing.assert_close(causal.encoder_last_hidden_state, full.encoder_last_hidden_state)
    torch.testing.assert_close(causal.logits, full.logits)
    prefix = model(**inputs, decoder_input_ids=decoder[:, :2], is_causal=True)
    torch.testing.assert_close(prefix.logits, full.logits[:, :2])


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_bart_broadcasts_source_padding_in_both_stacks(backend):
    model = Florence2ForConditionalGeneration(Florence2Config(**_settings(), attn_implementation=backend)).eval()
    ids = torch.tensor([[0, 7, 2, 1, 1], [0, 12, 13, 2, 1]])
    decoder = torch.tensor([[2, 0, 30], [2, 0, 22]])
    shapes = []

    def record_mask(module, args, kwargs):
        shapes.append(kwargs["attention_mask"].shape)

    layers = [model.get_encoder().layers[0].self_attn, model.get_decoder().layers[0].cross_attn]
    hooks = [layer.register_forward_pre_hook(record_mask, with_kwargs=True) for layer in layers]
    try:
        result = model(input_ids=ids, attention_mask=ids.ne(1), decoder_input_ids=decoder, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert shapes == [(2, 1, 1, 5), (2, 1, 1, 5)]
    for row, length in enumerate((3, 4)):
        trimmed = model(input_ids=ids[row:row + 1, :length], decoder_input_ids=decoder[row:row + 1], use_cache=False)
        torch.testing.assert_close(result.logits[row], trimmed.logits[0])


@torch.no_grad()
def test_florence_modality_access_and_label_scoring():
    model = Florence2ForConditionalGeneration(Florence2Config(**_settings())).eval()
    pixels = torch.randn(2, 3, 13, 17)
    assert model.get_encoder("image") is model.model.vision_tower
    image = model.get_encoder("image")(pixels)
    torch.testing.assert_close(image, model.get_image_features(pixels).last_hidden_state)
    ids = torch.tensor([[0, 14, 2], [0, 11, 2]])
    labels = torch.tensor([[0, 10, 2], [0, 2, -100]])
    memory = model.get_encoder()(input_ids=ids).last_hidden_state
    decoder = model.get_decoder()
    decoded = decoder(model.prepare_decoder_input_ids_from_labels(labels), encoder_hidden_states=memory, use_cache=False)
    expected = model.lm_head(decoded.last_hidden_state)
    actual = model(input_ids=ids, labels=labels, logits_to_keep=1)
    torch.testing.assert_close(actual.logits, expected)
    torch.testing.assert_close(actual.loss, torch.nn.functional.cross_entropy(expected.transpose(1, 2), labels))


def test_attn_conv_checkpoint_aliases():
    owner = "model.vision_tower.stages.0.0.0.attn_conv.weight"
    assert checkpoint_key("model.vision_tower.blocks.0.0.spatial_block.conv1.weight") == owner
    assert checkpoint_key("model.vision_tower.stages.0.0.0.attention_conv.weight") == owner
    assert checkpoint_key(owner) == owner
