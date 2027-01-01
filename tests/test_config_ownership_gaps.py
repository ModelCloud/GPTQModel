# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest

from gptqmodel import OffloadConfig, PlacementConfig, QuantizeConfig, RuntimeConfig, ServerConfig
from gptqmodel.quantization import config as config_module
from gptqmodel.quantization.config import AWQConfig, GPTQConfig, clone_config_for_module


@pytest.mark.parametrize("key,value", [
    ("runtime", RuntimeConfig(cpu_workers=2)), ("placement", PlacementConfig(device="cpu")),
    ("offload", OffloadConfig(enabled=False)), ("dynamic", {}), ("method", "awq"),
    ("_gguf_bits", "x"), ("_offload_temp_dir", None),
])
def test_run_and_internal_fields_never_reach_module_rules(key, value):
    rule = {"proj": {key: value}}
    with pytest.raises(TypeError, match=key):
        GPTQConfig(dynamic=rule)
    cfg = GPTQConfig()
    cfg.dynamic = rule
    with pytest.raises(TypeError, match=key):
        cfg.to_dict()
    with pytest.raises(TypeError, match=key):
        clone_config_for_module(cfg, "proj")
    with pytest.raises(TypeError, match=key):
        QuantizeConfig.from_quant_config({"bits": 4, "dynamic": rule})


@pytest.mark.parametrize("key,value", [("static_groups", False), ("damp_percent", 0.1)])
def test_dynamic_fields_follow_the_method(key, value):
    rule = {"proj": {key: value}}
    with pytest.raises(TypeError, match=key):
        AWQConfig(dynamic=rule)
    cfg = GPTQConfig.from_quant_config(GPTQConfig(dynamic=rule).to_dict())
    assert getattr(clone_config_for_module(cfg, "proj"), key) == value


def test_subclass_can_apply_its_own_dynamic_fields():
    @dataclass
    class Custom(GPTQConfig):
        custom_option: int = 2

    config = Custom(dynamic={"proj": {"custom_option": 3}})
    assert clone_config_for_module(Custom.from_quant_config(config.to_dict()), "proj").custom_option == 3
    assert config.custom_option == 2


@pytest.mark.parametrize("key,value", [
    ("group_size", 128), ("sym", False), ("desc_act", True), ("_gguf_bits", "x"), ("_offload_temp_dir", None),
])
def test_factory_rejects_fields_outside_gguf_constructor(key, value):
    with pytest.raises(TypeError, match=key):
        QuantizeConfig(method="gguf", bits="q4_k_m", **{key: value})


@pytest.mark.parametrize("kwargs", [
    {"port": True}, {"port": "80"}, {"port": 1.0}, {"mode": False}, {"mode": 1},
    {"async_mode": True}, {"host": 123}, {"allowed_hosts": "localhost"},
    {"allowed_hosts": [None]}, {"api_key": [1]}, {"api_key": False},
])
def test_serve_config_rejects_wrong_types(kwargs):
    with pytest.raises(TypeError):
        ServerConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"mode": "background"}, {"port": -1}, {"port": 65536}, {"host": " "}, {"api_key": ""}, {"allowed_hosts": [""]},
])
def test_serve_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ServerConfig(**kwargs)


def test_serve_config_valid_limits_and_defaults():
    assert ServerConfig().mode == "async"
    assert ServerConfig(port=0, api_key=[]).port == 0
    assert ServerConfig(port=65535, mode="async", allowed_hosts=["localhost"]).mode == "async"


@pytest.mark.parametrize("mode", [None, "sync", "async"])
def test_serve_forwards_mode_to_server(mode):
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptqmodel.models.base import BaseQModel

    with patch("gptqmodel.utils.openai_server.OpenAiServer") as server:
        if mode is None:
            BaseQModel.serve(SimpleNamespace())
        else:
            BaseQModel.serve(SimpleNamespace(), ServerConfig(mode=mode))
        server.return_value.start.assert_called_once_with(host="127.0.0.1", port=80, mode=mode or "async")


@pytest.mark.parametrize("key,value", [("group_size", -1), ("sym", True), ("desc_act", False)])
def test_gguf_dynamic_rejects_fixed_fields_even_at_defaults(key, value):
    with pytest.raises(TypeError, match=key):
        QuantizeConfig(method="gguf", bits="q4_k_m", dynamic={"proj": {key: value}})


@pytest.mark.parametrize("cls", config_module._CONCRETE_QUANTIZE_CONFIG_CLASSES)
def test_every_recipe_rejects_misplaced_run_settings(cls):
    kwargs = {"qesc_top_k": 4} if cls is config_module.QescConfig else {}
    for key in ("runtime", "offload", "placement"):
        with pytest.raises((TypeError, ValueError), match=key):
            cls(dynamic={"proj": {key: None}}, **kwargs)


def test_fitq_keeps_scale_search_at_recipe_scope():
    with pytest.raises(ValueError, match="scale_search"):
        config_module.FITQConfig(dynamic={"proj": {"scale_search": "full"}})
    cfg = config_module.FITQConfig(scale_search="full")
    assert QuantizeConfig.from_quant_config(cfg.to_dict()).scale_search == "full"
