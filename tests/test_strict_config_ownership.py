# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest

from gptqmodel import GPTQModel, QuantizeConfig, RuntimeConfig, TorchConfig
from gptqmodel.utils.backend_config import resolve_backend_config
from gptqmodel.utils.kernel import KernelConfig


def test_typed_default_cannot_be_overridden_by_kernel_snapshot():
    with pytest.raises(ValueError, match="torch_streaming"):
        resolve_backend_config(TorchConfig(streaming=False), KernelConfig(torch_streaming=True))


def test_no_kernel_constructor_override():
    with pytest.raises(TypeError, match="kernel"):
        QuantizeConfig(kernel=KernelConfig())


@pytest.mark.parametrize("alias,value", [
    ("wbits", 8), ("fmt", "awq"), ("version", "awq"), ("zero_point", True),
    ("quant_method", "awq"), ("checkpoint_format", "awq"),
])
def test_only_checkpoint_reader_accepts_aliases(alias, value):
    with pytest.raises(TypeError, match=alias):
        QuantizeConfig(bits=4, sym=True, method="gptq", format="gptq", **{alias: value})


def test_failed_load_preserves_recipe(monkeypatch):
    from gptqmodel.models import auto

    recipe = QuantizeConfig()
    def stop(*args, **kwargs):
        raise RuntimeError("injected prewarm failure")

    monkeypatch.setattr(auto, "_kick_quantize_prewarms", stop)
    with pytest.raises(RuntimeError, match="injected prewarm failure"):
        GPTQModel.load("unused", quant=recipe, runtime=RuntimeConfig(cpu_workers=2), backend=TorchConfig(streaming=True))
    assert recipe.runtime is None
    assert getattr(recipe, "_resolved_kernel", None) is None
    assert getattr(recipe, "_backend_config", None) is None
