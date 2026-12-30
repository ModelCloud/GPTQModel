# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.adapter.adapter import Lora
from gptqmodel.adapter.manager import AdapterManager
from gptqmodel.models.base import BaseQModel
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def _linear():
    module = TorchLinear(4, 32, False, True, 32, 32, compile=False)
    module.scales.fill_(1)
    module.qweight.zero_()
    module.qzeros.zero_()
    return module.eval()


def _lora(value):
    return Lora(rank=1, lora_A=torch.ones(32, 1), lora_B=torch.full((1, 32), float(value)))


def test_concurrent_scopes_and_nested_restore():
    model = torch.nn.Sequential(_linear())
    manager = AdapterManager(model)
    x = torch.ones(2, 32)
    base = model(x)
    for name in ("1", "2"):
        manager.register(name, {"0": _lora(int(name))}, dtype=x.dtype)
    barrier = Barrier(2, timeout=10)

    def run(name):
        with manager.use(name):
            barrier.wait()
            with manager.use(None):
                torch.testing.assert_close(model(x), base)
            with pytest.raises(RuntimeError), manager.use("1"):
                raise RuntimeError("cancelled")
            torch.testing.assert_close(model(x), base + 32 * int(name))
        assert model[0].adapter is None

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(run, ("1", "2")))
    torch.testing.assert_close(model(x), base)


def test_registration_checks_every_target_before_binding():
    model = torch.nn.Sequential(_linear(), _linear())
    manager = AdapterManager(model)
    bad = _lora(1)
    bad.lora_B = torch.zeros(1, 31)
    with pytest.raises(ValueError, match="lora_B"):
        manager.register("a", {"0": _lora(1), "1": bad}, dtype=torch.float32)
    assert vars(model[0])["adapter"] is None
    good = _lora(1)
    manager.register("a", {"0": good}, dtype=torch.float32)
    good.lora_B.zero_()
    with manager.use("a"):
        manager.unload("a")
        assert model[0].adapter.lora_B.sum().item() == 32
    with pytest.raises(KeyError), manager.use("a"):
        pytest.fail("unexpected selection")


def test_generate_scopes_loaded_peft_without_double_scaling(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.q = _linear()

        def generate(self, inputs, **kwargs):
            assert "adapters" not in kwargs
            return self.self_attn.q(inputs)

    model = BaseQModel.__new__(BaseQModel)
    torch.nn.Module.__init__(model)
    model.model = Model()
    model.tokenizer = None
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "r": 1, "lora_alpha": 3, "target_modules": ["q_proj"],
    }))
    save_file({
        "base_model.model.self_attn.q_proj.lora_A.weight": torch.ones(1, 32),
        "base_model.model.self_attn.q_proj.lora_B.weight": torch.ones(32, 1),
    }, str(tmp_path / "adapter_model.safetensors"))
    model.adapters.load("a", str(tmp_path), targets=["self_attn.q"], dtype=torch.float32)
    x = torch.ones(2, 32)
    base = model.model.self_attn.q(x)
    torch.testing.assert_close(model.generate(x, adapters="a"), base + 96)
    torch.testing.assert_close(model.generate(x), base)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
def test_segmented_projection_matches_independent_requests_and_restores_scope(device):
    model = torch.nn.Sequential(_linear()).to(device)
    manager = AdapterManager(model)
    for name, value in (("left", 1), ("right", -2)):
        manager.register(name, {"0": _lora(value)}, dtype=torch.float32)
    x = torch.arange(5 * 32, device=device, dtype=torch.float32).reshape(5, 32) / 16
    base = model(x)
    segments = [("left", 1), ("left", 1), (None, 1), ("right", 1), ("left", 1)]
    gains = x.new_tensor([1, 1, 0, -2, 1])[:, None]
    with manager.use("right"):
        output = manager.project_segments("0", x, segments)
        torch.testing.assert_close(output, base + x.sum(-1, keepdim=True) * gains)
        with pytest.raises(ValueError, match="row count"):
            manager.project_segments("0", x, segments[:-1])
        torch.testing.assert_close(model(x), base - 2 * x.sum(-1, keepdim=True))
    torch.testing.assert_close(model(x), base)


def test_binding_rejects_a_different_locked_activation_dtype():
    model = torch.nn.Sequential(_linear())
    model(torch.ones(1, 32))
    manager = AdapterManager(model)
    with pytest.raises(ValueError, match="locked"):
        manager.register("bad", {"0": _lora(1)}, dtype=torch.float16)
    assert vars(model[0])["adapter"] is None
