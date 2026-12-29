# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors import safe_open

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.dinov2 import Dinov2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.dinov2.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.dinov2.configuration import Dinov2Config
from gptqmodel.models.ports.dinov2.modeling import Dinov2Model
from gptqmodel.models.ports.native.auto import NativeModel, NativeProcessor


_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/ports/dinov2"
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_TINY = {"hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2, "image_size": 56, "patch_size": 14}


def test_released_dinov2_plan():
    config = Dinov2Config.load(_FIXTURE)
    with torch.device("meta"):
        model = Dinov2Model(config)
    assert len(model.state_dict()) == 223
    plan = ModulePlan.from_tree(Dinov2QModel.module_tree)
    assert len(model.encoder.layers) == 12
    for layer in model.encoder.layers:
        names = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in names if plan.find(name).quantize} == _PROJECTIONS


@torch.inference_mode()
def test_masked_rectangular_grid():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    ref = oracle.Dinov2Model(oracle.Dinov2Config(**_TINY, attn_implementation="eager")).eval()
    native = Dinov2Model(Dinov2Config(**_TINY, attn_implementation="eager")).eval()
    native.load_state_dict(normalize_checkpoint_state(ref.state_dict()), strict=True)
    pixels = torch.randn(2, 3, 42, 70, generator=torch.Generator().manual_seed(21))
    mask = torch.arange(30).reshape(2, 15) % 5 == 1
    actual = native(pixels, bool_masked_pos=mask, output_hidden_states=True)
    expected = ref(pixels, bool_masked_pos=mask, output_hidden_states=True)
    for field in ("pooler_output", "last_hidden_state", "hidden_states"):
        torch.testing.assert_close(actual[field], expected[field], rtol=1e-5, atol=2e-6)


@pytest.fixture()
def tiny_release(tmp_path):
    source = tmp_path / "bundle/variants/small"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(444)
        model = Dinov2Model(Dinov2Config(**_TINY)).eval().to(torch.bfloat16)
    state = model.state_dict()
    legacy = {
        "embeddings.patch_embeddings.projection.weight": "embedder.patch_embedding.weight",
        "encoder.layer.0.attention.attention.query.weight": "encoder.layers.0.self_attn.q.weight",
        "encoder.layer.0.layer_scale1.lambda1": "encoder.layers.0.attention_scale.weight",
    }
    for published, owner in legacy.items():
        assert checkpoint_key(published) == owner
        state[published] = state.pop(owner)
    model.save(source, state_dict=state)
    processor = json.loads((_FIXTURE / "preprocessor_config.json").read_text())
    processor["crop_size"] = {"height": 56, "width": 56}
    (source / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return source, model


def test_nested_image_features(tiny_release):
    source, expected = tiny_release
    bundle, subfolder = source.parents[1], "variants/small"
    proc = NativeProcessor.load(bundle, subfolder=subfolder, local_files_only=True)
    native = NativeModel.load(bundle, subfolder=subfolder, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(native.state_dict(), expected.state_dict(), rtol=0, atol=0)
    pixels = proc(Image.new("RGB", (98, 29), (13, 119, 76)))
    assert native(**pixels).last_hidden_state.shape == (1, 17, 64)


@pytest.mark.parametrize("recipe", ["gptq", "awq"])
def test_calibration_save_and_reload_preserve_dense_image_owners(tiny_release, tmp_path, recipe):
    source, dense = tiny_release
    quant = (
        GPTQConfig(bits=4, group_size=-1, desc_act=False, fallback=None, device="cpu")
        if recipe == "gptq" else AWQConfig(bits=4, group_size=-1, sym=False, device="cpu")
    )
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH,
            "hub": HubConfig(offline=True), "attn": SDPAttn()}
    working = GPTQModel.load(source, quant=quant, **opts)
    random = torch.Generator().manual_seed(19)
    examples = [working.processor(torch.randint(0, 256, (3, 80, 106), generator=random, dtype=torch.uint8))
                for _ in range(4)]
    working.quantize(CalibrationConfig(dataset=examples, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"encoder.layers.{index}.{projection}"
             for index in range(2) for projection in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, device="cpu", **opts)
    assert packed.processor.image_processor.crop_size == {"height": 56, "width": 56}
    held_out = Image.new("RGB", (92, 61), (15, 216, 143))
    with torch.inference_mode():
        before = working(**working.processor(held_out)).last_hidden_state
        after = packed(**packed.processor(held_out)).last_hidden_state
    assert after.dtype == torch.bfloat16 and after.isfinite().all()
    torch.testing.assert_close(after, before, atol=0, rtol=0)
