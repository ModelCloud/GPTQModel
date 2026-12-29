# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.swin import SwinQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.swin.configuration import SwinConfig
from gptqmodel.models.ports.swin.modeling import SwinForImageClassification
from gptqmodel.models.ports.swin.processing import SwinImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "swin"
_TINY = {"image_size": 64, "embed_dim": 8, "depths": [1, 2, 1, 2], "num_heads": [1, 2, 4, 8], "window_size": 2, "num_labels": 5}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_swin_released_layout_and_plan():
    config = SwinConfig.load(_RELEASE)
    with torch.device("meta"):
        model = SwinForImageClassification(config)
    layout = sorted((name, list(tensor.shape)) for name, tensor in model.state_dict().items())
    assert len(layout) == 233
    assert hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest() == (
        "2349cf5afbcb17e81b51a7f02e40b7150aa8321e79f9c4ffe846eb0fdefc843d"
    )
    plan = ModulePlan.from_tree(SwinQModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert paths - _TARGETS == {"self_attn", "input_layernorm", "pre_mlp_layernorm"}
        assert SwinQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_swin_published_names_and_shifted_windows(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.SwinForImageClassification(oracle.SwinConfig(**_TINY, attn_implementation="eager")).eval()
    reference.save_pretrained(tmp_path)
    native, report = SwinForImageClassification.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert all(name.endswith(".relative_position_index") for name in report["missing_keys"])
    assert not report["unexpected_keys"]
    pixels = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
    torch.testing.assert_close(native(pixels).logits, reference(pixels).logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_swin_packed_reload(tmp_path, method):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = SwinForImageClassification(SwinConfig(**_TINY)).eval()
    model.save(src)
    SwinImageProcessor.load(_RELEASE, size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, device="cpu", fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quant=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), device="cpu", **options)
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"encoder.stages.3.layers.{i}.{name}" for i in range(2) for name in _TARGETS
    }
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        torch.testing.assert_close(loaded(**pixels).logits, wrapper(**pixels).logits, atol=0, rtol=0)
