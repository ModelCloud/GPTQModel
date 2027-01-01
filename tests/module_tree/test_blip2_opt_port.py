# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BLIP-2 learned image queries, native OPT, and packed reload."""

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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.blip2 import Blip2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.blip2.checkpoint import checkpoint_key
from gptqmodel.models.ports.blip2.configuration import Blip2Config
from gptqmodel.models.ports.blip2.modeling import Blip2ForConditionalGeneration
from gptqmodel.models.ports.blip2.processing import Blip2ImageProcessor
from gptqmodel.utils.attn_mask import position_ids_from_mask


IMAGE_TOKEN = 18


@pytest.mark.parametrize(("image_size", "vocab", "image_id", "digest"), [
    (224, 50304, 50265, "4d7a3a0fbcb80c45a4c2850ae310e69724c8777e765f11da3185b1f8f03da8a9"),
    (364, 50272, None, "c073226fc1c4319fd5dc0490cc0057867154708ac375e3c851cb068aa86b3690"),
])
def test_released_checkpoint_inventory(image_size, vocab, image_id, digest):
    config = Blip2Config(
        image_token_index=image_id, vision_config={"image_size": image_size},
        text_config={
            "vocab_size": vocab, "hidden_size": 2560, "ffn_dim": 10240,
            "num_hidden_layers": 32, "num_attention_heads": 32, "eos_token_id": 50118,
        },
    )
    with torch.device("meta"):
        model = Blip2ForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 1248
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


def settings(image_id=IMAGE_TOKEN, **kwargs):
    return {
        "architectures": ["Blip2ForConditionalGeneration"],
        "num_query_tokens": 3,
        "image_token_index": image_id,
        "vision_config": {
            "hidden_size": 32, "intermediate_size": 64, "image_size": 16, "patch_size": 8,
            "num_attention_heads": 4, "num_hidden_layers": 2,
        },
        "qformer_config": {
            "hidden_size": 48, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 3,
        },
        "text_config": {
            "model_type": "opt", "vocab_size": 64, "hidden_size": 64, "ffn_dim": 64,
            "num_attention_heads": 4, "num_hidden_layers": 2, "max_position_embeddings": 64,
            "bos_token_id": 2, "eos_token_id": 63, "pad_token_id": 1,
        },
        **kwargs,
    }


def test_quantization_plan_owns_every_decoder_layer_weight():
    with torch.device("meta"):
        model = Blip2ForConditionalGeneration(Blip2Config(**settings()))
    plan = ModulePlan.from_tree(Blip2QModel.module_tree)
    layer = model.language_model.model.decoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert Blip2QModel.awq_fold_declarations(None, layer) == ()
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert [layer.cross_attn is not None for layer in model.qformer.layers] == [True, False, True]
    cross = model.qformer.layers[0].cross_attn.self
    assert cross.q.in_features == 48 and cross.k.in_features == 32


def test_rejects_other_language_and_qformer_layouts():
    options = settings()
    options["text_config"]["model_type"] = "mt5"
    with pytest.raises(ValueError, match="requires OPT or T5"):
        Blip2Config(**options)
    options = settings()
    options["qformer_config"]["use_qformer_text_input"] = True
    with pytest.raises(ValueError, match="learned queries"):
        Blip2Config(**options)


@pytest.mark.parametrize("image_id", [IMAGE_TOKEN, None])
@torch.no_grad()
def test_released_image_layouts_match_reference(image_id):
    transformers = pytest.importorskip("transformers")
    options = settings(image_id, attn_implementation="eager")
    reference = transformers.Blip2ForConditionalGeneration(transformers.Blip2Config(**options)).eval()
    with torch.no_grad():
        reference.query_tokens.copy_(torch.linspace(-0.3, 0.1, reference.query_tokens.numel()).view_as(reference.query_tokens))
    model = Blip2ForConditionalGeneration(Blip2Config(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 16 * 24).reshape(2, 3, 16, 24)
    text = torch.tensor([[2, 12, 13, 14], [1, 2, 15, 16]])
    ids = text if image_id is None else torch.cat((text.new_full((2, 3), image_id), text), dim=1)
    mask = ids.ne(1)
    labels = text.masked_fill(text.eq(1), -100)
    inputs = {"pixel_values": pixels, "input_ids": ids, "attention_mask": mask, "interpolate_pos_encoding": True}

    gen = {"max_new_tokens": 3, "num_beams": 2}
    image_features = reference.get_image_features(pixels, interpolate_pos_encoding=True)
    if image_id is None:
        embeddings = torch.cat((image_features.pooler_output, reference.language_model.get_input_embeddings()(text)), dim=1)
        mask = torch.cat((mask.new_ones((2, 3)), mask), dim=1)
        expected_logits = reference.language_model(inputs_embeds=embeddings, attention_mask=mask).logits[:, -4:]
        expected_ids = reference.language_model.generate(inputs_embeds=embeddings, attention_mask=mask, **gen)
        expected_ids = torch.cat((text.new_full((len(text), 1), 2), expected_ids), dim=-1)
    else:
        expected_logits = reference(**inputs).logits[:, -4:]
        expected_ids = reference.generate(**inputs, **gen)

    result = model(**inputs, labels=labels)
    torch.testing.assert_close(result.logits, expected_logits)
    torch.testing.assert_close(result.vision_outputs.last_hidden_state, image_features.last_hidden_state)
    torch.testing.assert_close(result.qformer_outputs.last_hidden_state, image_features.qformer_outputs.last_hidden_state)
    torch.testing.assert_close(model.get_image_features(pixels, True).pooler_output, image_features.pooler_output)
    expected_loss = torch.nn.functional.cross_entropy(
        expected_logits[:, :-1].reshape(-1, expected_logits.shape[-1]), labels[:, 1:].reshape(-1),
    )
    torch.testing.assert_close(result.loss, expected_loss)
    assert torch.equal(model.generate(**inputs, **gen), expected_ids)

    if image_id is not None:
        invalid = ids.clone()
        invalid[0, 0] = 2
        invalid[1, -1] = image_id
        with pytest.raises(ValueError, match="Each BLIP-2 image"):
            model(**{**inputs, "input_ids": invalid})
    else:
        text_positions = torch.tensor([[4, 7, 8, 10], [1, 0, 2, 4]])
        full_positions = torch.tensor([[0, 1, 2, 7, 10, 11, 13], [0, 1, 2, -1, 3, 5, 7]])
        actual_forced = model(**inputs, position_ids=text_positions)
        expected_forced = reference.language_model(
            inputs_embeds=embeddings, attention_mask=mask, position_ids=full_positions,
        )
        torch.testing.assert_close(actual_forced.logits, expected_forced.logits)
        torch.testing.assert_close(model(**inputs, position_ids=full_positions).logits, expected_forced.logits)
        trace = {"max_new_tokens": 3, "output_scores": True, "return_dict_in_generate": True, "use_cache": True}
        actual_trace = model.generate(**inputs, position_ids=text_positions, **trace)
        expected_trace = reference.language_model.generate(
            inputs_embeds=embeddings, attention_mask=mask, position_ids=full_positions, **trace,
        )
        assert len(actual_trace.scores) == len(expected_trace.scores) == 3
        torch.testing.assert_close(actual_trace.scores, expected_trace.scores)
        assert torch.equal(actual_trace.sequences[:, 1:], expected_trace.sequences)


@pytest.fixture(params=[IMAGE_TOKEN, None])
def checkpoint(tmp_path, request):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    source = tmp_path / "original"
    source.mkdir()
    vocabulary = {"<unk>": 0, "<pad>": 1, "</s>": 2, "two": 7, "birds": 8, "are": 9, "on": 10, "a": 11, "rock": 12,
                  "<image>": IMAGE_TOKEN}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="</s> $A", special_tokens=[("</s>", 2)])
    tokenizer.add_special_tokens(["<image>"])
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "bos_token": "</s>", "eos_token": "</s>",
        "pad_token": "<pad>", "unk_token": "<unk>",
    }))
    Blip2ImageProcessor(size={"height": 16, "width": 16}).save(source)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = Blip2ForConditionalGeneration(Blip2Config(**settings(request.param))).eval()
    tokens = model.qformer.query_tokens
    queries = torch.linspace(-0.31, 0.21, tokens.numel()).reshape_as(tokens)
    with torch.no_grad():
        tokens.copy_(queries)
    weights = model.state_dict()
    weights["query_tokens"] = weights.pop("qformer.query_tokens")
    query = "qformer.layers.0.cross_attn.self.k.weight"
    weights["qformer.encoder.layer.0.crossattention.attention.key.weight"] = weights.pop(query)
    projection = "language_model.model.decoder.layers.0.self_attn.q.weight"
    weights["language_model.model.decoder.layers.0.self_attn.q_proj.weight"] = weights.pop(projection)
    model.save(source, state_dict=weights)
    return source, queries, request.param


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_quantization_selects_opt_and_preserves_image_queries(checkpoint, tmp_path, quantizer):
    from PIL import Image

    source, queries, image_id = checkpoint
    quant = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantizer is GPTQConfig))
    quant.fallback = None
    model = GPTQModel.load(source, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model) is Blip2QModel
    rows = [model.processor(images=Image.new("RGB", (31, 24), color), text="two birds are on a rock", return_tensors="pt")
            for color in ("red", "green")]
    count = model.model.config.num_query_tokens if image_id is not None else 0
    assert rows[0].input_ids[0, count:count + 4].tolist() == [2, 7, 8, 9]
    if image_id is None:
        # Cover explicit layer-capture metadata from a processor-prepared text row.
        rows[0]["position_ids"] = position_ids_from_mask(rows[0].attention_mask)
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    model.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    torch.testing.assert_close(packed.model.qformer.query_tokens, queries, rtol=0, atol=0)
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    assert sum(hasattr(module, "qweight") for module in packed.model.language_model.modules()) == 12
    assert not any(hasattr(module, "qweight") for module in packed.model.qformer.modules())
    with torch.no_grad():
        logits = packed.model(**rows[0]).logits
        caption = packed.generate(pixel_values=rows[0].pixel_values, max_new_tokens=3)
    assert torch.isfinite(logits).all()
    expected_prefix = [image_id] * count + [2]
    assert caption[0, :len(expected_prefix)].tolist() == expected_prefix


@torch.no_grad()
def test_query_mask_uses_query_length_and_broadcasts_image_padding():
    model = Blip2ForConditionalGeneration(Blip2Config(**settings(attn_implementation="sdpa"))).eval()
    qformer = model.qformer
    features = torch.randn(2, 7, 32)
    image_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]])
    query_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    seen = []
    layer = qformer.layers[0]
    hook = layer.register_forward_pre_hook(lambda module, args: seen.append((args[2].shape, args[3].shape)))
    try:
        padded = qformer(features, attention_mask=query_mask, encoder_attention_mask=image_mask).last_hidden_state
    finally:
        hook.remove()
    assert seen == [((2, 1, 1, 3), (2, 1, 1, 7))]
    for row, length in enumerate((5, 6)):
        trimmed = qformer(features[row:row + 1, :length], attention_mask=query_mask[row:row + 1]).last_hidden_state
        torch.testing.assert_close(padded[row], trimmed[0])


@torch.no_grad()
def test_image_visibility_is_independent_of_language_causality():
    options = settings(attn_implementation="sdpa")
    options["vision_config"]["initializer_range"] = 0.1
    model = Blip2ForConditionalGeneration(Blip2Config(**options)).eval()
    model.qformer.query_tokens.normal_()
    pixels = torch.randn(2, 3, 16, 16)
    full = model.get_image_features(pixels)
    causal = model.get_image_features(pixels, is_causal=True)
    torch.testing.assert_close(causal.vision_outputs.last_hidden_state, full.vision_outputs.last_hidden_state)
    torch.testing.assert_close(causal.qformer_outputs.last_hidden_state, full.qformer_outputs.last_hidden_state)
