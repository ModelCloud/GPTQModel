# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

import json
from types import SimpleNamespace

import pytest

from gptqmodel import GPTQConfig, IterativeGPTQConfig, QuantizeConfig
from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module


@pytest.mark.parametrize("value", [False, None, {"max_rounds": 0}, IterativeGPTQConfig(0)])
def test_disabled_is_plain_gptq(value):
    cfg = GPTQConfig(bits=4, iterative=value)
    assert cfg.iterative is None
    assert cfg.iterative_gptq_storage_config() is cfg
    assert cfg.sym and "iterative" not in cfg.to_dict()["meta"]


@pytest.mark.parametrize("value", [-1, True, False, 1.25, "1"])
def test_invalid_cap(value):
    with pytest.raises(ValueError, match="max_rounds"):
        GPTQConfig(iterative={"max_rounds": value})


@pytest.mark.parametrize("value", [True, {"max_rounds": 3}, IterativeGPTQConfig(1)])
def test_init_and_storage_policies_round_trip(value):
    cfg = GPTQConfig(bits=3, iterative=value, dynamic={"proj": {"iterative": None}})
    storage = cfg.iterative_gptq_storage_config()
    assert cfg.sym and not storage.sym
    payload = json.loads(json.dumps(storage.to_dict()))
    for restored in (QuantizeConfig(**payload), QuantizeConfig.from_quant_config(payload)):
        assert restored.iterative == cfg.iterative
        assert not restored.sym
        opted_out = clone_gptq_config_for_module(restored, "proj")
        assert opted_out.sym and opted_out.iterative is None
        enabled = clone_gptq_config_for_module(restored, "other")
        assert enabled.sym and enabled.iterative == cfg.iterative


def test_dynamic_only():
    cfg = GPTQConfig(bits=4, dynamic={"proj": {"iterative": {"max_rounds": 2}}})
    storage = cfg.iterative_gptq_storage_config()
    assert not storage.sym
    assert clone_gptq_config_for_module(storage, "proj").iterative == IterativeGPTQConfig(2)
    assert clone_gptq_config_for_module(storage, "other").iterative is None


@pytest.mark.parametrize("overrides", [
    {"bits": 8}, {"sym": False}, {"group_size": 64}, {"static_groups": True},
    {"desc_act": True}, {"act_group_aware": False}, {"mock_quantization": True}, {"jointq": True},
])
def test_incompatible_configs(overrides):
    with pytest.raises(ValueError, match="iterative"):
        GPTQConfig(iterative=True, **overrides)


def test_osaq_and_iterative_gptq_orders_conflict():
    with pytest.raises(ValueError, match="iterative.*osaq"):
        GPTQConfig(iterative=True, osaq=True)
    cfg = GPTQConfig(iterative=True, dynamic={"proj": {"osaq": True}})
    with pytest.raises(ValueError, match="iterative.*osaq"):
        clone_gptq_config_for_module(cfg, "proj")


def test_symmetric_export_and_dynamic_mirror_override():
    option = IterativeGPTQConfig(export_mode="symmetric")
    cfg = GPTQConfig(bits=4, iterative=option)
    assert cfg.iterative_gptq_storage_config() is cfg
    restored = QuantizeConfig.from_quant_config(json.loads(json.dumps(cfg.to_dict())))
    assert restored.sym and restored.iterative == option
    mixed = GPTQConfig(bits=4, iterative=option, dynamic={"proj": {"iterative": True}})
    storage = mixed.iterative_gptq_storage_config()
    assert not storage.sym
    assert clone_gptq_config_for_module(storage, "proj").iterative.export_mode == "mirror"
    assert clone_gptq_config_for_module(storage, "other").iterative == option


@pytest.mark.parametrize("mode", [0, "signed", None, "Symmetric"])
def test_unknown_export_mode(mode):
    with pytest.raises(ValueError, match="export_mode"):
        IterativeGPTQConfig(export_mode=mode)


def test_checkpoint_gate_follows_enabled_dynamic_rules():
    for cap in (0, 1):
        cfg = GPTQConfig(dynamic={"proj": {"iterative": {"max_rounds": cap}}})
        model = SimpleNamespace(quantize_config=cfg, model=SimpleNamespace(config=SimpleNamespace(model_type="qwen2")))
        if cap:
            with pytest.raises(NotImplementedError, match="Iterative-GPTQ"):
                validate_checkpoint_support(model)
        else:
            validate_checkpoint_support(model)


def test_unrelated_metadata_does_not_change_plain_gptq():
    cfg = GPTQConfig(sym=False, meta={"iterative_gptq_symmetric_init": True})
    assert not clone_gptq_config_for_module(cfg, "proj").sym
