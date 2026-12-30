# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils.model import create_quant_module
from gptqmodel.weight_loader import Placement, WeightLoader, load_into_existing


def _model():
    model = nn.ModuleDict({"q": nn.Linear(32, 32), "out": nn.Linear(32, 32, bias=False)})
    for name in list(model):
        create_quant_module(
            name=name, linear_cls=TorchLinear, bits=4, desc_act=False, dynamic=None, group_size=32,
            module=model, submodule=model[name], sym=True, device=DEVICE.CPU, lm_head_name="lm_head",
            pack_dtype=torch.int32,
        )
    return model


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize("name", ["q", "out"])
def test_projection_bias_rejects_checkpoint_mismatch_before_copy(tmp_path, placed, name):
    model = _model()
    state = model.state_dict()
    state["q.qweight"] = torch.ones_like(state["q.qweight"])
    if name == "q":
        del state["q.bias"]
    else:
        state["out.bias"] = torch.zeros_like(state["q.bias"])
    save_file(state, str(tmp_path / "model.safetensors"))
    load = WeightLoader(Placement.single("cpu")).load if placed else load_into_existing
    with pytest.raises(RuntimeError, match=f"{name}.bias"):
        load(model, str(tmp_path))
    assert not model.q.qweight.any()


def test_projection_bias_scoped_rename_and_roundtrip(tmp_path):
    model = _model()
    state = model.state_dict()
    state["published.bias"] = torch.ones_like(state.pop("q.bias"))
    state["out.bias"] = torch.zeros(32)
    save_file(state, str(tmp_path / "model.safetensors"))
    WeightLoader(Placement.single("cpu"), key_converter=lambda k: k.replace("published.", "q.")).load(
        model, str(tmp_path), modules=["q"],
    )
    assert model.q.bias.eq(1).all()
    assert "out.bias" not in model.state_dict()
    assert model.q.projection_bias.name == "REQUIRED"
    assert model.out.projection_bias.name == "FORBIDDEN"


def test_projection_bias_partial_load_honors_skip_and_unrelated_keys(tmp_path):
    model = _model()
    state = {"q.qweight": torch.ones_like(model.q.qweight), "other.bias": torch.zeros(32)}
    save_file(state, str(tmp_path / "model.safetensors"))
    report = load_into_existing(model, str(tmp_path), skip=["q.bias"])
    assert model.q.qweight.eq(1).all()
    assert report.unexpected == ["other.bias"]
    assert "q.bias" not in report.missing
