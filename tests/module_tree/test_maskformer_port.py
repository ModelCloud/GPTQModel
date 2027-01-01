# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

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
from gptqmodel.models.definitions.mask2former import Mask2FormerQModel
from gptqmodel.models.definitions.maskformer import MaskFormerQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.mask2former.configuration import Mask2FormerConfig
from gptqmodel.models.ports.mask2former.modeling import Mask2FormerForUniversalSegmentation, Mask2FormerModel
from gptqmodel.models.ports.maskformer.configuration import MaskFormerConfig
from gptqmodel.models.ports.maskformer.modeling import MaskFormerForInstanceSegmentation, MaskFormerModel
from gptqmodel.models.ports.maskformer.processing import MaskFormerImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "maskformer"
_TINY = {
    "backbone_config": {
        "model_type": "swin",
        "image_size": 64,
        "embed_dim": 8,
        "depths": [1, 2, 1, 2],
        "num_heads": [1, 2, 4, 8],
        "window_size": 2,
    },
    "decoder_config": {
        "model_type": "detr",
        "num_queries": 4,
        "d_model": 32,
        "decoder_attention_heads": 4,
        "decoder_layers": 2,
        "decoder_ffn_dim": 64,
    },
    "num_queries": 4,
    "num_labels": 5,
    "fpn_feature_size": 32,
    "mask_feature_size": 32,
}
_SECOND = {
    "backbone_config": {**_TINY["backbone_config"], "out_features": ["stage1", "stage2", "stage3", "stage4"]},
    "hidden_dim": 32,
    "feature_size": 32,
    "mask_feature_size": 32,
    "num_queries": 4,
    "num_labels": 5,
    "num_attention_heads": 8,
    "encoder_feedforward_dim": 64,
    "dim_feedforward": 64,
    "decoder_layers": 5,
    "encoder_layers": 2,
}
_VARIANTS = pytest.mark.parametrize(
    ("model_cls", "options"),
    [(MaskFormerForInstanceSegmentation, _TINY), (MaskFormerModel, _TINY), (Mask2FormerForUniversalSegmentation, _SECOND), (Mask2FormerModel, _SECOND)],
)
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_mask2former_feature_loader_and_checkpoint_roots():
    from gptqmodel.models.definitions.mask2former import Mask2FormerFeaturesQModel
    from gptqmodel.models.local import local_model_loader_for_config
    from gptqmodel.models.ports.mask2former.checkpoint import normalize_checkpoint_state

    payload = {"model_type": "mask2former", "architectures": ["Mask2FormerModel"]}
    assert local_model_loader_for_config(payload) is Mask2FormerFeaturesQModel.loader
    name = "pixel_level_module.decoder.mask_projection.weight"
    for prefix in ("", "model."):
        assert normalize_checkpoint_state({prefix + name: 1}) == {"pyramid.mask_projection.weight": 1}
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_checkpoint_state({name: 1, "model." + name: 2})


def test_mask2former_released_layout():
    cfg = Mask2FormerConfig.load(_RELEASE.with_name("mask2former"))
    with torch.device("meta"):
        model = Mask2FormerForUniversalSegmentation(cfg)
    assert len(model.state_dict()) == 566
    assert len(model.decoder.layers) == 9
    assert model.decoder.layers[0].cross_attn.in_proj_weight.shape == (768, 256)
    assert model.pyramid.input_projections[0][0].weight.shape == (256, 768, 1, 1)
    assert Mask2FormerQModel.module_tree == MaskFormerQModel.module_tree
    with pytest.raises(ValueError, match="widths"):
        Mask2FormerConfig(feature_size=128)


def test_maskformer_released_layout_and_plan():
    config = MaskFormerConfig.load(_RELEASE)
    with torch.device("meta"):
        model = MaskFormerForInstanceSegmentation(config)
    assert len(model.state_dict()) == 432
    with torch.device("meta"):
        features = MaskFormerModel(config)
    assert len(features.state_dict()) == 423
    assert not hasattr(features, "class_predictor") and not hasattr(features, "mask_embedder")
    assert model.class_predictor.weight.shape == (151, 256)
    assert model.input_projection.weight.shape == (256, 768, 1, 1)
    plan = ModulePlan.from_tree(MaskFormerQModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert paths - _TARGETS == {"self_attn", "input_layernorm", "pre_mlp_layernorm"}
        assert MaskFormerQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_maskformer_semantics_and_mask_head():
    model = MaskFormerForInstanceSegmentation(MaskFormerConfig(**_TINY)).eval()
    x = torch.randn(2, 3, 64, 96)
    output = model(x)
    assert output.class_queries_logits.shape == (2, 4, 6)
    assert output.masks_queries_logits.shape == (2, 4, 16, 24)
    scores = (
        output.class_queries_logits.softmax(-1)[..., :-1].transpose(1, 2)
        @ output.masks_queries_logits.flatten(2).sigmoid()
    )
    processor = MaskFormerImageProcessor.load(_RELEASE)
    labels = processor.post_process_semantic_segmentation(output)
    torch.testing.assert_close(torch.stack(labels), scores.argmax(1).reshape(2, 16, 24))
    with pytest.raises(ValueError, match="Swin"):
        MaskFormerConfig(backbone_config={"model_type": "resnet"})


def test_maskformer_backend_and_encoder_match_reference():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.maskformer.configuration_maskformer_swin import MaskFormerSwinConfig as RefSwinConfig
    from transformers.models.maskformer.modeling_maskformer_swin import MaskFormerSwinBackbone

    from gptqmodel.models.ports.donut.checkpoint import checkpoint_key

    config = MaskFormerConfig(**_TINY)
    model = MaskFormerForInstanceSegmentation(config).eval()
    assert model.config._attn_implementation == "eager"
    assert model.encoder.config._attn_implementation == "eager"
    with pytest.raises(ValueError):
        MaskFormerForInstanceSegmentation(MaskFormerConfig(**_TINY, attn_implementation="sdpa"))

    reference_config = RefSwinConfig(
        **{key: value for key, value in _TINY["backbone_config"].items() if key != "model_type"},
        out_indices=[1, 2, 3, 4], out_features=["stage1", "stage2", "stage3", "stage4"],
        attn_implementation="eager",
    )
    reference = MaskFormerSwinBackbone(reference_config).eval()
    mapped = {}
    for name, value in reference.state_dict().items():
        if name.startswith("model.layernorm."):
            continue
        if name.startswith("model."):
            mapped[checkpoint_key("encoder." + name.removeprefix("model."))] = value
        else:
            mapped[name] = value
    report = model.load_state_dict(mapped, strict=False)
    assert not report.unexpected_keys
    assert not [name for name in report.missing_keys if name.startswith("encoder.")]

    pixels = torch.randn(2, 3, 64, 64)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        ref_dtype, local_dtype = reference.to(dtype), model.to(dtype)
        with torch.inference_mode():
            expected = ref_dtype(pixels.to(dtype), output_hidden_states=True).feature_maps
            actual = local_dtype.encode_pixels(pixels.to(dtype))
        for expected_map, actual_map in zip(expected, actual, strict=True):
            torch.testing.assert_close(actual_map, expected_map, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@_VARIANTS
def test_maskformer_packed_reload(tmp_path, method, model_cls, options):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = model_cls(model_cls.config_class(**options)).eval()
    model.save(src)
    MaskFormerImageProcessor.load(_RELEASE, size={"shortest_edge": 64, "longest_edge": 96}).save(src)
    loading = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(offload=OffloadConfig(enabled=method == GPTQConfig), bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **loading)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **loading)
    assert type(loaded.model) is model_cls
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"encoder.stages.3.layers.{i}.{name}" for i in range(2) for name in _TARGETS
    }
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        torch.testing.assert_close(dict(loaded(**pixels)), dict(wrapper(**pixels)), atol=0, rtol=0)


@torch.inference_mode()
@_VARIANTS
def test_maskformer_checkpoint_and_rectangular_logits(tmp_path, model_cls, options):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")

    config = getattr(oracle, model_cls.config_class.__name__)(**options, attn_implementation="eager")
    reference = getattr(oracle, model_cls.__name__)(config).eval()
    if model_cls in (Mask2FormerForUniversalSegmentation, Mask2FormerModel):
        reference.save_pretrained(tmp_path)
        native, report = model_cls.load(tmp_path, local_files_only=True, output_loading_info=True)
        # Newer oracle exports include a classifier-only norm absent from the released backbone.
        assert set(report["unexpected_keys"]) <= {"encoder.swin.layernorm.weight", "encoder.swin.layernorm.bias"}
        assert all(k.endswith("relative_position_index") for k in report["missing_keys"])
    else:
        native = model_cls(model_cls.config_class(**options, attn_implementation="eager")).eval()
        report = native.load_state_dict(native._normalize_checkpoint_state_dict(reference.state_dict()), strict=False)
        assert not report.unexpected_keys
        assert all(k.endswith("relative_position_index") for k in report.missing_keys)
    x = torch.randn(1, 3, 96, 128)
    expected = reference(x)
    actual = native(x)
    if model_cls is Mask2FormerModel:
        assert not hasattr(native, "class_predictor")
        assert not hasattr(native, "criterion")
        assert len(actual.masks_queries_logits) == options["decoder_layers"]
        torch.testing.assert_close(dict(actual), dict(expected), atol=1e-4, rtol=1e-4)
        return
    for key in (
        "class_queries_logits",
        "masks_queries_logits",
        "pixel_decoder_last_hidden_state",
        "transformer_decoder_last_hidden_state",
    ):
        if model_cls is MaskFormerModel and key.endswith("logits"):
            assert key not in actual
            continue
        torch.testing.assert_close(actual[key], expected[key], atol=1e-4, rtol=1e-4)


def test_maskformer_feature_loader_and_checkpoint_roots():
    from gptqmodel.models.definitions.maskformer import MaskFormerFeaturesQModel
    from gptqmodel.models.local import local_model_loader_for_config
    from gptqmodel.models.ports.maskformer.checkpoint import normalize_checkpoint_state

    payload = {"model_type": "maskformer", "architectures": ["MaskFormerModel"]}
    assert local_model_loader_for_config(payload) is MaskFormerFeaturesQModel.loader
    name = "pixel_level_module.decoder.mask_projection.weight"
    query = "transformer_module.queries_embedder.weight"
    for prefix in ("", "model."):
        assert normalize_checkpoint_state({prefix + name: 1, prefix + query: 2}) == {
            "mask_projection.weight": 1,
            "queries_embedder.weight": 2,
        }
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_checkpoint_state({name: 1, "model." + name: 2})
