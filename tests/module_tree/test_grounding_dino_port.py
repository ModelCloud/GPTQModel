# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.decoders import WordPiece as WordPieceDecoder
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.grounding_dino import GroundingDinoFeaturesQModel, GroundingDinoQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.grounding_dino.checkpoint import checkpoint_key, feature_checkpoint_key
from gptqmodel.models.ports.grounding_dino.configuration import GroundingDinoConfig
from gptqmodel.models.ports.grounding_dino.modeling import (
    GroundingDinoForObjectDetection,
    GroundingDinoModel,
    phrase_inputs,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/grounding_dino"
TEXT_PROJECTIONS = {
    "attention.self.q", "attention.self.k", "attention.self.v",
    "attention.output.out", "intermediate.up", "output.down",
}
RELEASED_KEYS = {
    "model.text_backbone.embeddings.token_embedding.weight": "model.text_backbone.embeddings.word_embeddings.weight",
    "model.text_backbone.encoder.layer.0.attention.self.q.weight": "model.text_backbone.encoder.layer.0.attention.self.query.weight",
    "model.vision_backbone.stage_norms.stage2.weight": "model.backbone.conv_encoder.model.hidden_states_norms.stage2.weight",
    "model.vision_backbone.stages.0.layers.0.self_attn.relative_position_index":
        "model.backbone.conv_encoder.model.encoder.layers.0.blocks.0.attention.self.relative_position_index",
    "model.decoder.layers.0.cross_attn_vision.v.weight": "model.decoder.layers.0.encoder_attn.value_proj.weight",
    "model.decoder.layers.0.cross_attn_text.v.weight": "model.decoder.layers.0.encoder_attn_text.value.weight",
    "box_head.layers.0.weight": "bbox_embed.0.layers.0.weight",
}


def test_released_owners_and_plan():
    config = GroundingDinoConfig.from_dict(json.loads((RELEASE / "config.json").read_text()))
    with torch.device("meta"):
        model = GroundingDinoForObjectDetection(config)
    state = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(state) == 990
    digest = hashlib.sha256(json.dumps(state, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "7a0edab918422b9462f6661bd3395dccd0ec9a7b03bf4cb019b9a8439ffda329"
    assert all(checkpoint_key(key) == key for key in state)
    for runtime, released in RELEASED_KEYS.items():
        assert checkpoint_key(released) == runtime
    plan = ModulePlan.from_tree(GroundingDinoQModel.module_tree)
    for layer in model.model.text_backbone.encoder.layer:
        projections = {
            name for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear) and plan.find(name) and plan.find(name).quantize
        }
        assert projections == TEXT_PROJECTIONS
    assert model.model.decoder.query_position_mlp.layers[0].weight is not model.box_head.layers[0].weight
    assert not hasattr(model.model.decoder, "bbox_embed")


def test_phrase_mask_truncates_after_finding_closing_delimiters():
    ids = torch.tensor([[101, 10, 11, 1012, 12, 1029, 102], [101, 20, 1012, 102, 0, 0, 0]])
    tokens, types, allowed, positions = phrase_inputs(ids, torch.zeros_like(ids), 5)
    assert tokens.tolist() == [[101, 10, 11, 1012, 12], [101, 20, 1012, 102, 0]]
    assert not types.any()
    assert positions.tolist() == [[0, 0, 1, 2, 0], [0, 0, 1, 0, 0]]
    assert torch.equal(allowed[0, 0, 1:4, 1:4], torch.ones((3, 3), dtype=torch.bool))
    assert allowed[0, 0, 1].tolist() == [False, True, True, True, False]
    assert allowed[1, 0, 2].tolist() == [False, True, True, False, False]
    assert allowed[:, 0].diagonal(dim1=1, dim2=2).all()
    with pytest.raises(ValueError, match="nonempty input_ids"):
        phrase_inputs(ids[:, :0], None, 5)


@pytest.fixture
def checkpoint(tmp_path, request):
    model_class = getattr(request, "param", GroundingDinoForObjectDetection)
    config = GroundingDinoConfig(
        architectures=[model_class.__name__],
        d_model=64, encoder_layers=1, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=128, decoder_ffn_dim=128, num_queries=12, max_text_len=32,
        backbone_config={"patch_size": 2, "embed_dim": 8, "depths": [2, 1, 1, 1],
                         "num_heads": [1, 2, 4, 8], "window_size": 3},
        text_config={"vocab_size": 1032, "hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2,
                     "intermediate_size": 64, "max_position_embeddings": 32},
    )
    with torch.random.fork_rng():
        torch.manual_seed(8)
        dense = model_class(config).eval()
    source = tmp_path / "model"
    config.save(source)
    weights = {RELEASED_KEYS.get(name, name): tensor for name, tensor in dense.state_dict().items()}
    if model_class is GroundingDinoModel:
        weights = {key.removeprefix("model."): value for key, value in weights.items()}
    save_file(
        weights,
        source / "model.safetensors", metadata={"format": "pt"},
    )
    tokens = {f"word{i}": i for i in range(1032)}
    reserved = {0: "[PAD]", 100: "[UNK]", 101: "[CLS]", 102: "[SEP]", 103: "[MASK]",
                7: "flower", 8: "pot", 9: "bird", 10: "tree", 11: "branch", 1012: ".", 1029: "?"}
    for index, token in reserved.items():
        tokens.pop(f"word{index}")
        tokens[token] = index
    tokenizer = Tokenizer(WordPiece(vocab=tokens, unk_token="[UNK]"))
    tokenizer.normalizer = BertNormalizer()
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.decoder = WordPieceDecoder()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 101), ("[SEP]", 102)],
    )
    tokenizer.add_special_tokens([reserved[i] for i in (0, 100, 101, 102, 103)])
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "BertTokenizer", "unk_token": "[UNK]", "pad_token": "[PAD]"}
    ))
    (source / "preprocessor_config.json").write_bytes((RELEASE / "preprocessor_config.json").read_bytes())
    return source, dense


@pytest.mark.parametrize("compute", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_offline_detector_with_padded_images_and_prompts(checkpoint, compute):
    source, dense = checkpoint
    model = GPTQModel.load(
        source, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), attn=EagerAttn(),
        dtypes=DtypeConfig(compute=compute),
    )
    images = [Image.new("RGB", (64, 32), "#67794f"), Image.new("RGB", (40, 48), "#5f788d")]
    inputs = model.processor(images=images, text=[["Flower POT", "bird"], ["tree"]], do_resize=False)
    assert inputs.input_ids.tolist() == [[101, 7, 8, 1012, 9, 1012, 102], [101, 10, 1012, 102, 0, 0, 0]]
    assert inputs.pixel_values.shape == (2, 3, 48, 64)
    assert inputs.pixel_mask.sum((1, 2)).tolist() == [32 * 64, 40 * 48]
    assert not inputs.pixel_values[0, :, 32:].any()
    actual = model(**inputs)
    if compute == torch.float32:
        torch.testing.assert_close(actual, dense(**inputs), rtol=1e-5, atol=1e-5)
    assert actual.pred_boxes.isfinite().all()
    assert actual.logits.shape == (2, 12, 32)
    assert actual.pred_boxes.shape == (2, 12, 4)
    assert actual.logits[1, :, 4:].isneginf().all()
    results = model.processor.post_process_grounded_object_detection(
        actual, threshold=0, target_sizes=[(32, 64), (48, 40)],
    )
    assert len(results[0]["text_labels"]) == 12
    assert all(a["boxes"].shape == (12, 4) and a["boxes"].dtype == torch.float32 for a in results)
    with pytest.raises(ValueError, match="one nonempty text prompt per image"):
        model.processor(images=images, text="tree.", do_resize=False)


@pytest.mark.parametrize("checkpoint", [GroundingDinoForObjectDetection, GroundingDinoModel], indirect=True)
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_detector_preserves_dense_owners_and_processor(checkpoint, tmp_path, method):
    source, dense = checkpoint
    options = {
        "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(),
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True),
    }
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, sym=method is GPTQConfig,
                   offload=OffloadConfig(enabled=method is GPTQConfig))
    model = GPTQModel.load(source, quantization=quant, **options)
    image = Image.new("RGB", (65, 49), "#cd914e")
    rows = [model.processor(images=image, text=labels, do_resize=False)
            for labels in (["bird", "tree"], ["flower pot", "branch"], ["tree", "bird", "branch"])]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / method.__name__
    model.save(destination)
    assert (destination / "preprocessor_config.json").is_file()
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), **options)
    inputs = packed.processor(images=image, text=["bird", "tree"], do_resize=False)
    torch.testing.assert_close(dict(inputs), dict(rows[0]), rtol=0, atol=0)
    owners = {path for path, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert owners == {f"model.text_backbone.encoder.layer.{i}.{leaf}" for i in range(2) for leaf in TEXT_PROJECTIONS}
    weights = packed.model.state_dict()
    for name, original in dense.state_dict().items():
        if name.rsplit(".", 1)[0] not in owners:
            torch.testing.assert_close(weights[name], original.to(weights[name].dtype), rtol=0, atol=0)
    with torch.inference_mode():
        output = packed(**inputs)
    if isinstance(dense, GroundingDinoModel):
        assert isinstance(packed, GroundingDinoFeaturesQModel)
        assert output.intermediate_hidden_states.shape == (1, 2, 12, 64)
        assert output.encoder_last_hidden_state_text.shape == (1, inputs.input_ids.size(1), 64)
        assert output.encoder_last_hidden_state_vision.isfinite().all()
        assert output.encoder_logits[..., :inputs.input_ids.size(1)].isfinite().all()
        torch.testing.assert_close(output.last_hidden_state, output.intermediate_hidden_states[:, -1])
        for boxes in output.intermediate_reference_points.unbind(1):
            torch.testing.assert_close(boxes, output.init_reference_points)
        with torch.inference_mode():
            torch.testing.assert_close(output, model(**inputs), atol=0, rtol=0)
        return
    assert output.logits[..., :inputs.input_ids.size(1)].isfinite().all()
    assert output.pred_boxes.isfinite().all()


def test_grounding_dino_backend_matches_reference():
    lib = pytest.importorskip("transformers", minversion="5.26.0")
    options = {
        "d_model": 32, "encoder_layers": 1, "decoder_layers": 2, "encoder_attention_heads": 4,
        "decoder_attention_heads": 4, "encoder_ffn_dim": 64, "decoder_ffn_dim": 64,
        "num_queries": 4, "max_text_len": 16,
        "backbone_config": {
            "model_type": "swin", "patch_size": 2, "embed_dim": 8, "depths": [1, 1, 1, 1],
            "num_heads": [1, 2, 4, 8], "window_size": 2,
        },
        "text_config": {
            "model_type": "bert", "vocab_size": 32, "hidden_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "intermediate_size": 32, "max_position_embeddings": 16,
        },
    }
    reference = lib.GroundingDinoForObjectDetection(lib.GroundingDinoConfig(**options))
    native = GroundingDinoForObjectDetection(GroundingDinoConfig(**options))
    assert reference.config._attn_implementation == "eager"
    assert native.config.resolved_attn == "eager"
    assert reference.model.backbone.conv_encoder.model.config._attn_implementation == "sdpa"
    assert native.model.vision_backbone.config.resolved_attn == "sdpa"
    with pytest.raises(ValueError):
        lib.GroundingDinoForObjectDetection(
            lib.GroundingDinoConfig(**options, attn_implementation="sdpa")
        )
    with pytest.raises(ValueError):
        GroundingDinoForObjectDetection(GroundingDinoConfig(**options, attn_implementation="sdpa"))


def test_grounding_dino_feature_plan():
    config = GroundingDinoConfig.from_dict(json.loads((RELEASE / "config.json").read_text()))
    with torch.device("meta"):
        model = GroundingDinoModel(config)
    state = model.state_dict()
    assert len(state) == 974
    assert all(feature_checkpoint_key(key) == key for key in state)
    assert feature_checkpoint_key("backbone.conv_encoder.model.swin.layernorm.weight") in state
    plan = ModulePlan.from_tree(GroundingDinoFeaturesQModel.module_tree)
    for layer in model.model.text_backbone.encoder.layer:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == TEXT_PROJECTIONS
