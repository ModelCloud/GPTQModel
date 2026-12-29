# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.vit_mae import ViTMAEQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vit_mae.checkpoint import checkpoint_key
from gptqmodel.models.ports.vit_mae.configuration import ViTMAEConfig
from gptqmodel.models.ports.vit_mae.modeling import ViTMAEForPreTraining
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": 16,
    "patch_size": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "hidden_size": 32,
    "intermediate_size": 64,
    "decoder_hidden_size": 32,
    "decoder_num_attention_heads": 4,
    "decoder_num_hidden_layers": 1,
    "decoder_intermediate_size": 64,
}
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_vit_mae_released_projection_plan():
    config = ViTMAEConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "vit_mae")
    with torch.device("meta"):
        model = ViTMAEForPreTraining(config)
    assert len(model.state_dict()) == 334
    assert model.decoder.prediction.weight.shape == (768, 512)
    plan = ModulePlan.from_tree(ViTMAEQModel.module_tree)
    for layer in model.vit.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


@pytest.mark.parametrize("normalize", [True, False])
@torch.inference_mode()
def test_vit_mae_matches_reference(normalize):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager", norm_pix_loss=normalize)
    reference = oracle.ViTMAEForPreTraining(oracle.ViTMAEConfig(**opts)).eval()
    native = ViTMAEForPreTraining(ViTMAEConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(key): value for key, value in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 1536).reshape(2, 3, 16, 16)
    noise = torch.rand(2, 16, generator=torch.Generator().manual_seed(143))
    actual, expected = native(pixels, noise=noise), reference(pixels, noise=noise)
    torch.testing.assert_close(native.unpatchify(native.patchify(pixels)), pixels)
    for field in ("logits", "ids_restore", "mask", "loss"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="one noise"):
        native(pixels, noise=noise[:, 1:])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_vit_mae_packed_reload(tmp_path, recipe):
    source = tmp_path / "variants/base"
    dense = ViTMAEForPreTraining(ViTMAEConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    state["vit.embeddings.cls_token"] = state.pop("vit.embedder.class_embedding")
    state["decoder.mask_token"] = state.pop("decoder.mask_embedding")
    state["decoder.decoder_layers.0.attention.attention.query.weight"] = state.pop(
        "decoder.layers.0.self_attn.q.weight"
    )
    assert set(map(checkpoint_key, state)) == set(dense.state_dict())
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    working = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(noise=torch.rand(1, 16, generator=rng), **working.processor(im, return_tensors="pt")) for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"vit.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, device="cpu", hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 16, 16)
    inputs["noise"] = torch.rand(1, 16, generator=rng)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).logits, working(**inputs).logits, atol=0, rtol=0)
