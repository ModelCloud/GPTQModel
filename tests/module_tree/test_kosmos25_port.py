# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, HubConfig, ShardConfig
from gptqmodel.models.definitions.kosmos25 import Kosmos25QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.kosmos25.checkpoint import checkpoint_key
from gptqmodel.models.ports.kosmos25.configuration import Kosmos25Config
from gptqmodel.models.ports.kosmos25.modeling import Kosmos25ForConditionalGeneration
from gptqmodel.models.ports.kosmos25.processing import Kosmos25ImageProcessor, Kosmos25Processor
from gptqmodel.models.ports.runtime import TokenizersBackend


def test_released_sharded_inventory_and_plan():
    with torch.device("meta"):
        model = Kosmos25ForConditionalGeneration(Kosmos25Config())
    shapes = {name: list(value.shape) for name, value in model.state_dict().items() if name != "lm_head.weight"}
    assert len(shapes) == 614
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "cc6b23bc5f1acf17714df3dc8ed22acb1f2a7d7044838fe3e2ad5492a2cc59ad"
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    layer = model.text_model.layers[0]
    plan = ModulePlan.from_tree(Kosmos25QModel.module_tree)
    specs = [plan.find(name.rpartition(".")[0]) for name in layer.state_dict()]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert len({spec.template for spec in specs if spec.quantize}) == 6
    assert Kosmos25QModel.awq_fold_declarations(None, layer) == ()


def settings():
    return {
        "latent_query_num": 3,
        "text_config": {"embed_dim": 32, "attention_heads": 4, "layers": 2, "ffn_dim": 64, "vocab_size": 26},
        "vision_config": {
            "hidden_size": 16, "num_attention_heads": 4, "head_dim": 4, "num_hidden_layers": 2,
            "intermediate_size": 32, "patch_embed_hidden_size": 12, "max_num_patches": 32,
        },
        "attn_implementation": "eager",
    }


def images():
    pixels = np.arange(25 * 15 * 3, dtype=np.uint8).reshape(25, 15, 3)
    return [Image.fromarray(pixels), Image.fromarray(pixels.swapaxes(0, 1))]


@torch.no_grad()
def test_processor_vision_segment_embeddings_and_cached_decode_match_reference():
    hf = pytest.importorskip("transformers")
    native_processor = Kosmos25ImageProcessor(patch_size={"height": 2, "width": 2}, max_patches=24)
    external_processor = hf.Kosmos2_5ImageProcessor(patch_size={"height": 2, "width": 2}, max_patches=24)
    actual_patches = native_processor(images(), return_tensors="pt")
    reference_patches = external_processor(images(), return_tensors="pt")
    torch.testing.assert_close(dict(actual_patches), dict(reference_patches), check_dtype=False,
                               atol=1e-6, rtol=1e-5)

    config = hf.Kosmos2_5Config(**settings())
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(470)
        reference = hf.Kosmos2_5ForConditionalGeneration(config).eval()
        for parameter in reference.vision_model.parameters():
            if parameter.ndim > 1:
                parameter.normal_(std=0.12)
        reference.text_model.model.segment_emb.weight.copy_(torch.linspace(-0.3, 0.2, 64).reshape(2, 32))
    native = Kosmos25ForConditionalGeneration(Kosmos25Config(**settings())).eval()
    native.load_state_dict({checkpoint_key(name): tensor for name, tensor in reference.state_dict().items()}, strict=True)
    tokens = torch.tensor([[0, 4, 0, 0, 0, 5, 6, 15], [1, 0, 4, 0, 0, 0, 5, 7]])
    slots = torch.tensor([[0, -1, 1, 1, 1, -1, 0, 0], [0, 0, -1, 1, 1, 1, -1, 0]])
    shared = {"input_ids": tokens, "attention_mask": tokens.ne(1).long(), "image_embeds_position_mask": slots}
    actual = {**shared, "flattened_patches": actual_patches.flattened_patches}
    expected = {**shared, "flattened_patches": reference_patches.flattened_patches}
    native_out = native(**actual, use_cache=False, output_hidden_states=True, output_attentions=True)
    reference_out = reference(**expected, use_cache=False, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(native_out.logits, reference_out.logits, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(native_out.hidden_states, reference_out.hidden_states, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(native_out.attentions, reference_out.attentions)
    torch.testing.assert_close(native_out.image_outputs.last_hidden_state, reference_out.image_outputs.last_hidden_state)
    torch.testing.assert_close(native_out.image_outputs.pooler_output, reference_out.image_outputs.pooler_output)
    assert torch.equal(native.generate(**actual, max_new_tokens=3), reference.generate(**expected, max_new_tokens=3))
    single = {name: value[:1] for name, value in actual.items()}
    assert torch.equal(native.generate(**single, max_new_tokens=3), native.generate(**single, max_new_tokens=3, use_cache=False))


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "dense"
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<image>", "</image>", "<ocr>", "<md>", "<bbox>", "<x_1>", "<y_2>", "</bbox>"]
    vocab = {token: index for index, token in enumerate(tokens)}
    graph = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    graph.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    graph.add_special_tokens(tokens[:8])
    tokenizer = TokenizersBackend(tokenizer_object=graph, bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    image_processor = Kosmos25ImageProcessor(patch_size={"height": 2, "width": 2}, max_patches=24)
    Kosmos25Processor(image_processor, tokenizer, num_image_tokens=3).save(root)
    with torch.random.fork_rng():
        torch.manual_seed(738)
        model = Kosmos25ForConditionalGeneration(Kosmos25Config(**settings())).eval()
    names = {
        "text_model.token_embedding.weight": "text_model.model.embed_tokens.weight",
        "text_model.segment_embedding.weight": "text_model.model.segment_emb.weight",
        "vision_model.patch_embedding.proj.weight": "vision_model.embeddings.patch_projection.weight",
        "image_to_text_projection.query_embeddings": "image_to_text_projection.latent_query",
    }
    source = {names.get(name, name): value for name, value in model.state_dict().items() if name != "lm_head.weight"}
    model.save(root, state_dict=source, shard=ShardConfig(layout="flat", max_shard_size=20000))
    return root, model


def test_processor_uses_tokenicer_and_signed_slots(checkpoint):
    root, _ = checkpoint
    processor = Kosmos25Processor.load(root)
    result = processor(images=images(), text=["<ocr>", "<md>"], padding=True, return_tensors="pt")
    assert result.input_ids.tolist() == [[0, 4, 0, 0, 0, 5, 6], [0, 4, 0, 0, 0, 5, 7]]
    assert result.image_embeds_position_mask.tolist() == [[0, -1, 1, 1, 1, -1, 0]] * 2
    assert result.flattened_patches.shape == (2, 24, 14)
    assert result.width.tolist() == [6, 12]
    assert result.height.tolist() == [12, 6]
    assert processor.tokenizer.convert_tokens_to_ids("<x_1>") == 9


def test_local_loader_selects_nested_processor_assets(checkpoint, tmp_path):
    source, _ = checkpoint
    root = shutil.copytree(source, tmp_path / "repo")
    subfolder = "releases/receipt"
    selected = shutil.copytree(source, root / subfolder)
    root_preprocessor = root / "preprocessor_config.json"
    preprocessor = json.loads(root_preprocessor.read_text())
    preprocessor["max_patches"] = 16
    root_preprocessor.write_text(json.dumps(preprocessor))
    selected_tokenizer = selected / "tokenizer.json"
    tokenizer = json.loads(selected_tokenizer.read_text())
    tokenizer["model"]["vocab"]["<receipt>"] = 12
    selected_tokenizer.write_text(json.dumps(tokenizer))

    load_options = {"revision": "fixture", "auth": "fixture-token", "local_files_only": True}
    direct = Kosmos25QModel.loader.load_processor(selected, **load_options)
    root_processor = Kosmos25QModel.loader.load_processor(root, **load_options)
    model = GPTQModel.load(root, hub=HubConfig(subfolder=subfolder, revision=load_options["revision"], offline=True), auth=load_options["auth"], device="cpu", backend=BACKEND.TORCH)
    inputs = {"images": images()[:1], "text": "<ocr> <receipt>"}
    actual = model.processor(**inputs)
    root_batch = root_processor(**inputs)
    torch.testing.assert_close(dict(actual), dict(direct(**inputs)), rtol=0, atol=0)
    assert actual.input_ids.tolist() == [[0, 4, 0, 0, 0, 5, 6, 12]]
    assert root_batch.input_ids.tolist() == [[0, 4, 0, 0, 0, 5, 6, 3]]
    assert actual.flattened_patches.shape == (1, 24, 14)
    assert root_batch.flattened_patches.shape == (1, 16, 14)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_sharded_checkpoint_quantize_and_reload(checkpoint, tmp_path, method):
    source, dense = checkpoint
    assert (source / "model.safetensors.index.json").is_file()
    quant = method(bits=4, group_size=16, device="cpu", offload_to_disk=method is GPTQConfig)
    quant.fallback = None
    model = GPTQModel.load(source, dtype=torch.bfloat16, quant=quant, backend=BACKEND.TORCH)
    assert "text_model.segment_embedding" in model.calibration_device_module_paths()
    if method is GPTQConfig:
        assert model.checkpoint_source.resolve_tensor_source("text_model.segment_embedding", "weight")[0] == "text_model.model.segment_emb.weight"
    batch = model.processor(images=images(), text=["<ocr>", "<md> <bbox>"], padding=True, padding_side="left")
    assert batch.attention_mask[0, 0] == 0
    observed_segments = []

    def capture_segments(module, args):
        assert args[0].device == module.weight.device
        observed_segments.append(args[0].detach().cpu())

    hook = model.model.text_model.segment_embedding.register_forward_pre_hook(capture_segments)
    try:
        model.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    finally:
        hook.remove()
    torch.testing.assert_close(observed_segments[0], batch.image_embeds_position_mask.ne(0).long())
    output = tmp_path / "packed"
    model.save(output)
    packed = GPTQModel.load(output, dtype=torch.bfloat16, device="cpu", backend=BACKEND.TORCH)
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    assert all(sum(hasattr(leaf, "qweight") for leaf in layer.modules()) == 6 for layer in packed.model.text_model.layers)
    segment = packed.model.text_model.segment_embedding.weight
    torch.testing.assert_close(segment, dense.text_model.segment_embedding.weight.to(segment), rtol=0, atol=0)
    for name, value in packed.model.vision_model.state_dict().items():
        torch.testing.assert_close(value, dense.vision_model.state_dict()[name].to(value), rtol=0, atol=0)
    inputs = packed.processor(images=images(), text=["<ocr>", "<md>"], return_tensors="pt")
    assert packed.generate(**inputs, max_new_tokens=2).shape[1] > inputs.input_ids.shape[1]
