# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil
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
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.lw_detr import LwDetrQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.lw_detr.checkpoint import checkpoint_key
from gptqmodel.models.ports.lw_detr.configuration import LwDetrConfig
from gptqmodel.models.ports.lw_detr.modeling import LwDetrForObjectDetection
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures/ports/lw_detr"
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_released_inventory_and_window_plan():
    with torch.device("meta"):
        model = LwDetrForObjectDetection(LwDetrConfig.load(_RELEASE))
    shapes = {key: list(t.shape) for key, t in model.state_dict().items()}
    assert len(shapes) == 405
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "f670602e9df74bd2b10f76483386b9cc7e23ddc544c40182f6ee3e532ed20f98"
    )
    plan = ModulePlan.from_tree(LwDetrQModel.module_tree)
    for layer in model.model.backbone.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == _TARGETS
        assert all(plan.find(k).quantize or "!" in plan.find(k).flags for k in owners)
        assert LwDetrQModel.awq_fold_declarations(None, layer) == []


def test_single_scale_backbone_configuration():
    assert LwDetrConfig().backbone_config.layers_hidden == 6
    with pytest.raises(ValueError, match="single-scale"):
        LwDetrConfig(num_feature_levels=2)
    with pytest.raises(ValueError, match="windowed ViT"):
        LwDetrConfig(backbone_config={"model_type": "dinov2"})
    with pytest.raises(ValueError, match="pretrained patch grid"):
        LwDetrConfig(backbone_config={"pretrain_image_size": 0})


def _model():
    config = LwDetrConfig(
        backbone_config={
            "model_type": "lw_detr_vit",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 8,
            "image_size": 64,
            "pretrain_image_size": 32,
            "num_windows": 4,
            "num_windows_side": 2,
            "window_block_indices": [0],
            "out_indices": [1, 2],
        },
        hidden_size=32,
        projector_out_channels=32,
        decoder_layers=1,
        decoder_ffn_dim=64,
        group_detr=2,
        num_queries=5,
        num_labels=3,
        c2f_num_blocks=1,
    )
    return LwDetrForObjectDetection(config).eval()


@torch.inference_mode()
def test_window_locality_and_image_separation():
    model = _model()
    pixels = torch.randn(2, 3, 64, 96)
    seen = []

    def record(module, inputs):
        seen.append(inputs[0].shape)

    hooks = [layer.self_attn.register_forward_pre_hook(record) for layer in model.model.backbone.layers]
    output = model(pixels)
    for hook in hooks:
        hook.remove()
    assert seen == [(8, 24, 32), (2, 96, 32)]
    assert output.logits.shape == (2, 5, 3)
    torch.testing.assert_close(output.pred_boxes[:1], model(pixels[:1]).pred_boxes)
    with pytest.raises(ValueError, match="complete windows"):
        model(pixels[:, :, :60])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_windowed_encoder_pack_and_reload(tmp_path, method):
    root = tmp_path / "dense"
    root.mkdir()
    shutil.copy(_RELEASE / "preprocessor_config.json", root)
    dense = _model()
    weights = dense.state_dict()
    for key in (
        "model.backbone.backbone.encoder.layer.0.attention.attention.query.weight",
        "model.backbone.backbone.encoder.layer.1.gamma_1",
        "model.decoder.layers.0.cross_attn.attention_weights.weight",
        "model.backbone.projector.scale_layers.0.projector_layer.bottlenecks.0.conv1.conv.weight",
    ):
        weights[key] = weights.pop(checkpoint_key(key))
    dense.save(root, state_dict=weights)
    options = {
        "attn": SDPAttn(),
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
    }
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapped = GPTQModel.load(root, quantization=quant, **options)
    rows = [wrapped.processor(torch.randint(256, (3, 64, 96), dtype=torch.uint8), do_resize=False) for _ in range(3)]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapped.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as archive:
        assert {k for k in archive.keys() if k.endswith(".qweight")} == {
            f"model.backbone.layers.{i}.{key}.qweight" for i in range(2) for key in _TARGETS
        }
        for name in (
            "model.backbone.layers.1.attn_scale.weight",
            "model.decoder.layers.0.cross_attn.weight_projection.weight",
        ):
            torch.testing.assert_close(archive.get_tensor(name), dense.state_dict()[name].bfloat16())
    loaded = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), **options)
    with torch.inference_mode():
        inputs = rows[0].to(dtype=torch.bfloat16)
        before, after = wrapped(**inputs), loaded(**inputs)
        torch.testing.assert_close(before.logits, after.logits, rtol=0, atol=0)
        torch.testing.assert_close(before.pred_boxes, after.pred_boxes, rtol=0, atol=0)


@torch.inference_mode()
def test_padded_candidates_cannot_displace_real_queries():
    model = _model()
    pixels = torch.randn(1, 3, 64, 96)
    valid = torch.ones(1, 64, 96)
    valid[:, :, 64:] = 0
    expected = model(pixels, pixel_mask=valid)

    # Make every padded candidate outrank all real proposals before masking.
    def raise_padding_scores(module, inputs, output):
        output.unflatten(1, (8, 12))[:, :, 8:] = 1000

    hook = model.model.enc_out_class_embed[0].register_forward_hook(raise_padding_scores)
    actual = model(pixels, pixel_mask=valid)
    hook.remove()
    torch.testing.assert_close(actual.pred_boxes, expected.pred_boxes, atol=0, rtol=0)
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)


def _vit_dropout_configs():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.lw_detr.configuration_lw_detr import LwDetrViTConfig

    from gptqmodel.models.ports.lw_detr.configuration import LwDetrVisionConfig

    common = {"hidden_size": 16, "num_attention_heads": 4, "mlp_ratio": 4, "dropout_prob": 0.5, "qkv_bias": True}
    ref = LwDetrViTConfig(**common)
    local = LwDetrVisionConfig(
        **common,
        patch_size=8,
        image_size=64,
        pretrain_image_size=16,
        num_windows=4,
        num_windows_side=2,
        out_indices=[1],
        window_block_indices=[0],
    )
    ref._attn_implementation = "eager"
    local._attn_implementation = "eager"
    return ref, local


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vit_attention_training_dropout_matches_reference(dtype):
    from transformers.models.lw_detr.modeling_lw_detr import LwDetrViTAttention

    from gptqmodel.models.ports.lw_detr.modeling import WindowAttn

    ref_cfg, local_cfg = _vit_dropout_configs()
    ref = LwDetrViTAttention(ref_cfg)
    local = WindowAttn(local_cfg, qkv_bias=True)
    with torch.no_grad():
        for parameter in local.parameters():
            parameter.normal_(0, 0.2)
    mapping = {
        "q.weight": "q_proj.weight",
        "q.bias": "q_proj.bias",
        "k.weight": "k_proj.weight",
        "v.weight": "v_proj.weight",
        "v.bias": "v_proj.bias",
        "out.weight": "o_proj.weight",
        "out.bias": "o_proj.bias",
    }
    ref_state = ref.state_dict()
    local_state = local.state_dict()
    for local_key, ref_key in mapping.items():
        ref_state[ref_key] = local_state[local_key]
    ref.load_state_dict(ref_state, strict=True)
    ref = ref.to(dtype)
    local = local.to(dtype)
    states = torch.randn(2, 9, 16, generator=torch.Generator().manual_seed(4), dtype=dtype)
    ref.train()
    local.train()
    torch.manual_seed(7)
    expected, expected_weights = ref(states)
    torch.manual_seed(7)
    actual, actual_weights = local(states)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vit_mlp_training_dropout_matches_reference(dtype):
    from transformers.models.lw_detr.modeling_lw_detr import LwDetrViTMlp

    from gptqmodel.models.ports.lw_detr.modeling import LwDetrMLP

    ref_cfg, local_cfg = _vit_dropout_configs()
    ref = LwDetrViTMlp(ref_cfg, in_features=16, hidden_features=64)
    local = LwDetrMLP(local_cfg)
    with torch.no_grad():
        for parameter in local.parameters():
            parameter.normal_(0, 0.2)
    ref_state = ref.state_dict()
    local_state = local.state_dict()
    for local_name, ref_name in (("up", "fc1"), ("down", "fc2")):
        for suffix in ("weight", "bias"):
            ref_state[f"{ref_name}.{suffix}"] = local_state[f"{local_name}.{suffix}"]
    ref.load_state_dict(ref_state, strict=True)
    ref = ref.to(dtype)
    local = local.to(dtype)
    states = torch.randn(2, 9, 16, generator=torch.Generator().manual_seed(4), dtype=dtype)
    ref.train()
    local.train()
    torch.manual_seed(7)
    expected = ref(states)
    torch.manual_seed(7)
    actual = local(states)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
