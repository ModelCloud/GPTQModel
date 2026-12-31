# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers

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
from gptqmodel.models.definitions.kosmos2 import Kosmos2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.kosmos2.checkpoint import checkpoint_key
from gptqmodel.models.ports.kosmos2.configuration import Kosmos2Config
from gptqmodel.models.ports.kosmos2.modeling import Kosmos2ForConditionalGeneration
from gptqmodel.models.ports.kosmos2.processing import Kosmos2Processor
from gptqmodel.models.ports.native.clip.image_processing_clip import CLIPImageProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend


def test_released_checkpoint_geometry_and_plan():
    with torch.device("meta"):
        model = Kosmos2ForConditionalGeneration(Kosmos2Config())
    shapes = {key: list(tensor.shape) for key, tensor in model.state_dict().items() if key != "lm_head.weight"}
    assert len(shapes) == 885
    # The published inventory pins the original checkpoint spelling.
    shapes = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): v for k, v in shapes.items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "c413f385345bb82fbb37b8f77c96b0871a7198fa2eef175a93080bf878363959"
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    layer = model.text_model.layers[0]
    plan = ModulePlan.from_tree(Kosmos2QModel.module_tree)
    owners = {name.rpartition(".")[0] for name in layer.state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert Kosmos2QModel.awq_fold_declarations(None, layer) == ()


def settings():
    return {
        "latent_query_num": 3,
        "text_config": {"embed_dim": 32, "attention_heads": 4, "layers": 2, "ffn_dim": 64, "vocab_size": 64},
        "vision_config": {
            "image_size": 16, "patch_size": 8, "hidden_size": 16, "num_attention_heads": 4,
            "num_hidden_layers": 1, "intermediate_size": 32,
        },
        "attn_implementation": "eager",
    }


@torch.no_grad()
def test_image_conditioning_and_cached_generation_match_reference():
    hf = pytest.importorskip("transformers")
    with torch.random.fork_rng():
        torch.manual_seed(267)
        reference = hf.Kosmos2ForConditionalGeneration(hf.Kosmos2Config(**settings())).eval()
        native = Kosmos2ForConditionalGeneration(Kosmos2Config(**settings())).eval()
        pixels = torch.randn(2, 3, 16, 16)
    native.load_state_dict({checkpoint_key(name): tensor for name, tensor in reference.state_dict().items()}, strict=True)
    input_ids = torch.tensor([[0, 4, 5, 6, 10, 11], [1, 0, 4, 5, 6, 10]])
    slots = torch.tensor([[0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0]])
    batch = {"input_ids": input_ids, "pixel_values": pixels, "image_embeds_position_mask": slots,
             "attention_mask": input_ids.ne(1).long()}
    native_out = native(**batch, output_hidden_states=True, output_attentions=True)
    reference_out = reference(**batch, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(native_out.logits, reference_out.logits, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(native_out.attentions, reference_out.attentions)
    torch.testing.assert_close(native_out.image_outputs.pooler_output, reference_out.image_outputs.pooler_output)
    torch.testing.assert_close(native_out.image_outputs.last_hidden_state, reference_out.image_outputs.last_hidden_state)
    options = {"max_new_tokens": 3, "num_beams": 2}
    assert torch.equal(native.generate(**batch, **options), reference.generate(**batch, **options))
    unpadded = {k: v[:1] for k, v in batch.items()}
    assert torch.equal(native.generate(**unpadded, **options), native.generate(**unpadded, **options, use_cache=False))
    bad_slots = slots.clone()
    bad_slots[0, 1] = 0
    bad_slots[1, 5] = 1
    with pytest.raises(ValueError, match="one image slot per projected image embedding"):
        native(**{**batch, "image_embeds_position_mask": bad_slots})


def _tiny_tokenizer(path):
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<image>", "</image>", "<grounding>", "<phrase>", "</phrase>",
              "<object>", "</object>", "<patch_index_0000>", "<patch_index_0033>", "<patch_index_1023>"]
    graph = Tokenizer(models.BPE(unk_token="<unk>"))
    graph.pre_tokenizer = pre_tokenizers.Whitespace()
    graph.train_from_iterator(
        ["A dog on grass", "Two dogs sit in the grass", "unquoted text to encode"],
        trainer=trainers.BpeTrainer(vocab_size=64, special_tokens=tokens),
    )
    graph.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tokenizer = TokenizersBackend(tokenizer_object=graph, bos_token="<s>", pad_token="<pad>",
                                  eos_token="</s>", unk_token="<unk>")
    tokenizer.save(path)
    return tokenizer


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "dense"
    tokenizer = _tiny_tokenizer(source)
    clip = CLIPImageProcessor(size={"height": 16, "width": 16}, do_center_crop=False)
    processor = Kosmos2Processor(clip, tokenizer, num_image_tokens=3)
    processor.save(source)
    with torch.random.fork_rng():
        torch.manual_seed(766)
        model = Kosmos2ForConditionalGeneration(Kosmos2Config(**settings())).eval()
    norm = model.text_model.layers[0].self_attn.context_layernorm
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.4, 1.2, 32))
    weights = model.state_dict()
    for native, released in (
        ("text_model.token_embedding.weight", "text_model.model.embed_tokens.weight"),
        ("text_model.layers.0.self_attn.context_layernorm.weight", "text_model.model.layers.0.self_attn.inner_attn_ln.weight"),
        ("image_to_text_projection.query_embeddings", "image_to_text_projection.latent_query"),
    ):
        weights[released] = weights.pop(native)
    weights.pop("lm_head.weight")
    model.save(source, state_dict=weights)
    return source, model


def image():
    pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    return Image.fromarray(pixels)


def test_grounding_processor_slots_and_phrase_spans(checkpoint):
    source, _ = checkpoint
    processor = Kosmos2Processor.load(source)
    data = processor(images=[image(), image()], text=["A dog", "A dog on grass"], padding=True,
                     padding_side="left", return_tensors="pt")
    assert data.pixel_values.shape == (2, 3, 16, 16)
    assert data.image_embeds_position_mask.sum(-1).tolist() == [3, 3]
    assert data.input_ids[data.image_embeds_position_mask.bool()].reshape(2, 3).tolist() == [[4, 5, 6]] * 2
    assert not (data.image_embeds_position_mask.bool() & ~data.attention_mask.bool()).any()
    assert data.attention_mask[0, 0] == 0
    grounded = processor(images=image(), text="<grounding>A <phrase>dog</phrase>", bboxes=[[(0, 33)]],
                         return_tensors="pt")
    assert processor.tokenizer.convert_tokens_to_ids("<patch_index_0033>") in grounded.input_ids[0].tolist()
    output = ("<image></image><grounding> A <phrase> tree </phrase> and "
              "<phrase> dog </phrase><object><patch_index_0000><patch_index_0033></delimiter_of_multi_objects/>"
              "<patch_index_0000><patch_index_1023></object>.</s>")
    caption, boxes = processor.post_process_generation(output)
    assert caption == "A  tree  and  dog ."
    assert boxes == [("dog", (14, 17), [(0.015625, 0.015625, 0.046875, 0.046875),
                                      (0.015625, 0.015625, 0.984375, 0.984375)])]
    assert caption[slice(*boxes[0][1])] == "dog"


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_grounded_caption_round_trip(checkpoint, tmp_path, method):
    source, dense = checkpoint
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    config.fallback = None
    model = GPTQModel.load(source, dtypes=DtypeConfig(compute=torch.bfloat16), quantization=config, backend=BACKEND.TORCH)
    if method is GPTQConfig:
        name, *_ = model.checkpoint_source.resolve_tensor_source("text_model.token_embedding", "weight")
        assert name == "text_model.model.embed_tokens.weight"
    batch = model.processor(images=image(), text="<grounding>A dog on grass", return_tensors="pt")
    model.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    model.save(output)
    packed = GPTQModel.load(output, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    for layer in packed.model.text_model.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 6
    saved_norm = packed.model.text_model.layers[0].self_attn.context_layernorm.weight
    torch.testing.assert_close(saved_norm, dense.text_model.layers[0].self_attn.context_layernorm.weight.to(saved_norm))
    for key, weight in packed.model.vision_model.state_dict().items():
        torch.testing.assert_close(weight, dense.vision_model.state_dict()[key].to(weight))
    inputs = packed.processor(images=image(), text="<grounding>A dog on grass", return_tensors="pt")
    torch.testing.assert_close(dict(inputs), dict(batch))
    assert packed.generate(**inputs, max_new_tokens=2).shape[1] > inputs.input_ids.shape[1]
