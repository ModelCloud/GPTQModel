# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import inspect

import pytest

from gptqmodel import BatchingConfig, GPTQModel, P2PConfig, PlacementConfig, QuantizeConfig, ServeConfig
from gptqmodel.models.base import BaseQModel


@pytest.mark.parametrize("options", [
    {"device": "cpu"}, {"p2p": P2PConfig()}, {"placement": "cpu"}, {"dtype": "auto"},
])
def test_removed_load_controls_fail_before_access(options):
    with pytest.raises(TypeError, match="PlacementConfig|DtypeConfig"):
        GPTQModel.load("unused", **options)


def test_conflicting_peer_policy_preserves_quant_config():
    quant = QuantizeConfig(placement=PlacementConfig(p2p=P2PConfig(mode="off")))
    with pytest.raises(ValueError, match="Conflicting P2P"):
        GPTQModel.load("unused", quantization=quant, placement=PlacementConfig(p2p=P2PConfig(mode="on")))
    assert quant.placement.p2p.mode == "off"


def test_serve_contract():
    assert "secret" not in repr(ServeConfig(api_key="secret"))
    with pytest.raises(TypeError):
        ServeConfig(batching=True)
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            BatchingConfig(max_batch_size=invalid)


def test_quantize_has_one_adapter_and_fusion_policy():
    assert {"adapter", "fuse"}.isdisjoint(inspect.signature(BaseQModel.quantize).parameters)
    assert "adapter" not in inspect.signature(BaseQModel.requantize).parameters


def test_every_kernel_field_has_a_typed_owner():
    from dataclasses import fields

    from gptqmodel.utils import backend_config
    from gptqmodel.utils.kernel import KernelConfig

    shared = set(backend_config.RuntimeConfig().kernel_options())
    backend_fields = set()
    for selector in vars(backend_config).values():
        if (inspect.isclass(selector) and issubclass(selector, backend_config.BackendConfig)
                and not inspect.isabstract(selector)):
            backend_fields.update(selector().kernel_options())
    assert shared.isdisjoint(backend_fields)
    assert shared | backend_fields == {field.name for field in fields(KernelConfig)}
