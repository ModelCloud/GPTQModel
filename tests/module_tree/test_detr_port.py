# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, GPTQConfig, GPTQModel, HubConfig, SDPAttn
from gptqmodel.models.definitions.detr import DetrQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.detr.checkpoint import checkpoint_key
from gptqmodel.models.ports.detr.configuration import DetrConfig
from gptqmodel.models.ports.detr.modeling import DetrForObjectDetection
from gptqmodel.models.ports.detr.processing import DetrProcessor
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures/ports/detr"
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_coco_checkpoint_inventory_and_encoder_plan():
    config = DetrConfig.from_dict(json.loads((_RELEASE / "config.json").read_text()))
    with torch.device("meta"):
        native = DetrForObjectDetection(config)
    shapes = {k: list(t.shape) for k, t in native.state_dict().items()}
    assert len(shapes) == 534
    assert (
        hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
        == "0258aede4486f1499768d4e2f6c03c42cc3c861d4de3f881374a7177b33687f8"
    )
    plan = ModulePlan.from_tree(DetrQModel.module_tree)
    for layer in native.model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == _TARGETS
        assert all(plan.find(key).quantize or "!" in plan.find(key).flags for key in owners)
        assert DetrQModel.awq_fold_declarations(None, layer) == []


def _model():
    return DetrForObjectDetection(
        DetrConfig(
            num_labels=3,
            num_queries=5,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            decoder_layers=1,
            decoder_ffn_dim=64,
        )
    ).eval()


@torch.inference_mode()
def test_padding_mask_excludes_spatial_tokens_from_queries():
    processor = DetrProcessor.load(_RELEASE)
    batch = processor(
        [torch.zeros(3, 64, 96, dtype=torch.uint8), torch.zeros(3, 64, 64, dtype=torch.uint8)], do_resize=False
    )
    assert batch.pixel_mask.sum((1, 2)).tolist() == [6144, 4096]
    model = _model()
    result = model(**batch)
    assert result.logits.shape == (2, 5, 4)
    assert result.pred_boxes.shape == (2, 5, 4)
    assert not torch.equal(result.logits[1], model(batch.pixel_values).logits[1])
    with pytest.raises(ValueError, match="mask"):
        model(batch.pixel_values, pixel_mask=batch.pixel_mask[:1])
    with pytest.raises(ValueError, match="nonempty"):
        model(batch.pixel_values[:0])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_encoder_quantization_and_reload(tmp_path, method):
    root = tmp_path / "dense"
    root.mkdir()
    shutil.copy(_RELEASE / "preprocessor_config.json", root)
    dense = _model()
    state = dense.state_dict()
    for key in (
        "model.backbone.conv_encoder.model.conv1.weight",
        "model.encoder.layers.0.self_attn.q_proj.weight",
        "model.decoder.layers.0.encoder_attn.out_proj.bias",
    ):
        state[key] = state.pop(checkpoint_key(key))
    dense.save(root, state_dict=state)
    options = {
        "attn": SDPAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)
    }
    config = method(bits=4, group_size=16, device="cpu", fallback=None, offload_to_disk=method is GPTQConfig)
    model = GPTQModel.load(root, quant=config, **options)
    rows = [model.processor(torch.randint(256, (3, 96, 128), dtype=torch.uint8), do_resize=False) for _ in range(3)]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as f:
        assert {key for key in f.keys() if key.endswith(".qweight")} == {
            "model.encoder.layers.0." + leaf + ".qweight" for leaf in _TARGETS
        }
        for key in ("model.backbone.conv1.weight", "model.decoder.layers.0.cross_attn.out.bias"):
            torch.testing.assert_close(f.get_tensor(key), dense.state_dict()[key].bfloat16())
    loaded = GPTQModel.load(dst, device="cpu", **options)
    assert isinstance(loaded.processor, DetrProcessor)
    with torch.inference_mode():
        inputs = rows[0].to(dtype=torch.bfloat16)
        before, after = model(**inputs), loaded(**inputs)
        torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
        torch.testing.assert_close(before.pred_boxes, after.pred_boxes, atol=0, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_masked_features_cannot_affect_valid_encoder_tokens_or_object_queries(attention):
    from gptqmodel.models.ports.detr.modeling import DetrStack, spatial_positions

    config = DetrConfig(hidden_size=32, num_hidden_layers=2, decoder_layers=1, attn_implementation=attention)
    encoder = DetrStack(config).eval()
    decoder = DetrStack(config, decoder=True).eval()
    features = torch.randn(1, 6, 32)
    valid = torch.tensor([[[True, True, False], [True, True, False]]])
    positions = spatial_positions(valid, 32)
    mask = torch.zeros(1, 1, 1, 6).masked_fill(~valid.flatten(1)[:, None, None], -torch.inf)
    query = torch.randn(1, 3, 32)

    def detect(values):
        memory = encoder(values, position_embeddings=positions, attention_mask=mask)
        result = decoder(
            torch.zeros_like(query), position_embeddings=query, attention_mask=mask, memory=memory, spatial=positions
        )
        return memory, result

    memory, result = detect(features)
    features[:, 2::3] *= -50
    shifted, after = detect(features)
    assert not torch.equal(memory[:, 2::3], shifted[:, 2::3])
    torch.testing.assert_close(memory[valid.flatten(1)], shifted[valid.flatten(1)], atol=0, rtol=0)
    torch.testing.assert_close(result, after, atol=0, rtol=0)
