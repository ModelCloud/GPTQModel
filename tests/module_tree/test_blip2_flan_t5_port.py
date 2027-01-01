# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BLIP-2 FLAN-T5 image encoding, separate head, and paired calibration."""

import hashlib
import json
from pathlib import Path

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


IMAGE_TOKEN = 18


def test_released_xl_checkpoint_inventory():
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "ports" / "blip2" / "flan_t5_xl_config.json"
    config = Blip2Config.from_dict(json.loads(fixture.read_text()))
    with torch.device("meta"):
        model = Blip2ForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 1289
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "36dfec1145f23e71c0c74d05f114da4e6546f357cacb99357d2c1809e1970956"


def settings(**kwargs):
    return {
        "architectures": ["Blip2ForConditionalGeneration"],
        "num_query_tokens": 3,
        "image_token_index": IMAGE_TOKEN,
        "use_decoder_only_language_model": False,
        "vision_config": {
            "hidden_size": 32, "intermediate_size": 64, "image_size": 16, "patch_size": 8,
            "num_attention_heads": 4, "num_hidden_layers": 2,
        },
        "qformer_config": {
            "hidden_size": 48, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 2,
        },
        "text_config": {
            "model_type": "t5", "vocab_size": 64, "d_model": 64, "d_ff": 64, "d_kv": 16,
            "num_heads": 4, "num_layers": 2, "feed_forward_proj": "gated-gelu", "dense_act_fn": "gelu",
            "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0,
            "tie_word_embeddings": False,
        },
        **kwargs,
    }


def test_flan_plan_targets_nested_t5_decoder_with_separate_head():
    with torch.device("meta"):
        model = Blip2ForConditionalGeneration(Blip2Config(**settings()))
    assert model.config.is_encoder_decoder
    assert model.get_encoder() is model.language_model.encoder
    assert model.get_encoder(modality="image") is model.vision_model
    assert not model.config.tie_word_embeddings
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    tree = Blip2QModel._resolve_effective_module_tree(model, None)
    assert tree[:-1] == ["language_model", "decoder", "layers", "#"]
    plan = ModulePlan.from_tree(tree)
    for block in model.language_model.decoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in block.state_dict()}
        specs = [plan.find(name) for name in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 11
    assert Blip2QModel.awq_fold_declarations(None, model.language_model.decoder.layers[0]) == ()


@torch.no_grad()
def test_flan_image_conditioned_loss_and_cached_generation_match_reference():
    transformers = pytest.importorskip("transformers")
    options = settings(attn_implementation="eager")
    reference = transformers.Blip2ForConditionalGeneration(transformers.Blip2Config(**options)).eval()
    reference.query_tokens.copy_(torch.linspace(-0.31, 0.21, reference.query_tokens.numel()).view_as(reference.query_tokens))
    model = Blip2ForConditionalGeneration(Blip2Config(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 16 * 24).reshape(2, 3, 16, 24)
    ids = torch.tensor([[18, 18, 18, 4, 7, 1], [18, 18, 18, 5, 1, 0]])
    mask = ids.ne(0)
    targets = torch.tensor([[10, 11, 12, 1], [9, 1, -100, -100]])
    inputs = {"pixel_values": pixels, "input_ids": ids, "attention_mask": mask, "interpolate_pos_encoding": True}
    actual = model(**inputs, labels=targets)
    expected = reference(**inputs, labels=targets)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.language_model_outputs.encoder_last_hidden_state,
                               expected.language_model_outputs.encoder_last_hidden_state)
    torch.testing.assert_close(actual.qformer_outputs.last_hidden_state, expected.qformer_outputs.last_hidden_state)

    generation = {"max_new_tokens": 4, "num_beams": 2, "return_dict_in_generate": True,
                  "output_scores": True, "use_cache": True}
    answer = model.generate(**inputs, **generation)
    reference_answer = reference.generate(**inputs, **generation)
    assert torch.equal(answer.sequences, reference_answer.sequences)
    torch.testing.assert_close(answer.scores, reference_answer.scores)


@pytest.fixture
def checkpoint(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    source = tmp_path / "original"
    source.mkdir()
    vocabulary = {"<pad>": 0, "</s>": 1, "<unk>": 2, "two": 7, "birds": 8, "are": 9, "on": 10, "a": 11, "rock": 12,
                  "<image>": IMAGE_TOKEN}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tokenizer.add_special_tokens(["<image>"])
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>",
    }))
    Blip2ImageProcessor(size={"height": 16, "width": 16}).save(source)
    with torch.random.fork_rng():
        torch.manual_seed(197)
        model = Blip2ForConditionalGeneration(Blip2Config(**settings())).eval()
    weights = model.state_dict()
    head = weights["language_model.lm_head.weight"].clone()
    embedding = weights.pop("language_model.encoder.token_embedding.weight")
    weights["language_model.shared.weight"] = embedding
    weights["language_model.decoder.embed_tokens.weight"] = embedding.clone()
    native = "language_model.decoder.layers.0.cross_attn.k.weight"
    released = "language_model.decoder.block.0.layer.1.EncDecAttention.k.weight"
    weights[released] = weights.pop(native)
    model.save(source, state_dict=weights)
    return source, head


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_flan_cpu_round_trip_keeps_t5_encoder_and_head_dense(checkpoint, tmp_path, quantizer):
    from PIL import Image

    source, head = checkpoint
    quant = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantizer is GPTQConfig))
    quant.fallback = None
    wrapper = GPTQModel.load(source, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    image = Image.new("RGB", (29, 19), "red")
    inputs = wrapper.processor(images=image, text="two birds are on a rock", return_tensors="pt")
    assert inputs.input_ids[0, :5].tolist() == [18, 18, 18, 7, 8]
    with pytest.raises(ValueError, match="target labels"):
        wrapper.prepare_dataset([inputs], min_length=1)
    rows = [
        {**inputs, "labels": torch.tensor([[7, 8, 1, -100, -100]])},
        {**inputs, "decoder_input_ids": torch.tensor([[0, 11, 12, 1]])},
    ]
    prepared = wrapper.prepare_dataset(rows, min_length=1)
    assert prepared[0]["decoder_input_ids"].tolist() == [[0, 7, 8, 1, 0]]
    assert prepared[0]["decoder_attention_mask"].tolist() == [[True, True, True, True, False]]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    packed = GPTQModel.load(destination, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    text = packed.model.language_model
    assert text.config.decoder.activation_function == "gelu"
    assert sum(hasattr(module, "qweight") for module in text.decoder.modules()) == 22
    assert not any(hasattr(module, "qweight") for module in text.encoder.modules())
    assert packed.model.get_input_embeddings().weight is not packed.model.get_output_embeddings().weight
    torch.testing.assert_close(packed.model.get_output_embeddings().weight, head.bfloat16(), rtol=0, atol=0)
    with torch.no_grad():
        logits = packed.model(**{**inputs, "decoder_input_ids": prepared[0]["decoder_input_ids"]}).logits
        caption = packed.generate(pixel_values=inputs.pixel_values, max_new_tokens=3)
    assert torch.isfinite(logits).all()
    assert caption.shape[0] == 1 and caption[0, 0] == 0
