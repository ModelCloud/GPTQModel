# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

# GPU=-1

import pytest

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.p2p import P2PConfig, configure_p2p, get_p2p_config


@pytest.fixture(autouse=True)
def _restore_p2p_policy():
    previous = get_p2p_config()
    try:
        yield
    finally:
        configure_p2p(previous)


def test_quantize_config_round_trips_p2p_mode_from_meta():
    cfg = QuantizeConfig(placement=PlacementConfig(p2p=P2PConfig(mode="off")), offload=OffloadConfig(enabled=False))

    payload = cfg.to_dict()
    assert payload["meta"]["p2p"]["mode"] == "off"

    reloaded = QuantizeConfig.from_quant_config(payload)

    assert isinstance(reloaded.placement.p2p, P2PConfig)
    assert reloaded.placement.p2p.mode == "off"
    assert configure_p2p(reloaded.placement.p2p).mode == "off"
    assert reloaded.to_dict()["meta"]["p2p"] == reloaded.placement.p2p.to_dict()


def test_quantize_config_round_trips_full_p2p_policy():
    policy = P2PConfig(
        mode="on",
        probe=True,
        probe_mib=7,
        min_gbps=12.0,
        min_ratio=2.0,
        use_torch_replicate=True,
        use_rocm_nested_peer_copy=True,
    )
    cfg = QuantizeConfig(placement=PlacementConfig(p2p=policy), offload=OffloadConfig(enabled=False))

    reloaded = QuantizeConfig.from_quant_config(cfg.to_dict())

    assert reloaded.placement.p2p == policy


def test_quantize_config_p2p_survives_save(tmp_path):
    policy = P2PConfig(
        mode="off",
        probe=True,
        probe_mib=7,
        min_gbps=9.5,
        min_ratio=1.5,
        use_torch_replicate=True,
        use_rocm_nested_peer_copy=True,
    )
    cfg = QuantizeConfig(placement=PlacementConfig(p2p=policy), offload=OffloadConfig(enabled=False))

    cfg.save(tmp_path)
    loaded = QuantizeConfig.load(tmp_path)

    assert isinstance(loaded.placement.p2p, P2PConfig)
    assert loaded.placement.p2p == policy
    assert loaded.to_dict()["meta"]["p2p"] == policy.to_dict()


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"mode": "on"}, P2PConfig(mode="on")),
        (P2PConfig(mode="on"), P2PConfig(mode="on")),
        ({}, P2PConfig()),
        (None, None),
    ],
    ids=["dict", "config", "empty-dict", "none"],
)
def test_top_level_p2p_overrides_stale_meta_policy(override, expected):
    cfg = QuantizeConfig(placement=PlacementConfig(p2p=P2PConfig(mode="off")), offload=OffloadConfig(enabled=False))
    payload = cfg.to_dict()

    restored = QuantizeConfig.from_quant_config({**payload, "p2p": override})

    assert restored.placement.p2p == expected
    assert restored.to_dict()["meta"]["p2p"] == (expected.to_dict() if expected is not None else None)
    assert payload["meta"]["p2p"]["mode"] == "off"


@pytest.mark.parametrize("missing", [False, True], ids=["null", "legacy-missing"])
def test_quantize_config_without_p2p_keeps_default_none(missing):
    cfg = QuantizeConfig(offload=OffloadConfig(enabled=False))
    payload = cfg.to_dict()
    assert payload["meta"]["p2p"] is None
    if missing:
        del payload["meta"]["p2p"]

    reloaded = QuantizeConfig.from_quant_config(payload)

    assert cfg.placement.p2p is None
    assert reloaded.placement.p2p is None


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ("off", "must be a P2PConfig, dict, or None"),
        ({"mode": "invalid"}, "P2PConfig.mode must be"),
        ({"probe_mib": "invalid"}, "P2PConfig.probe_mib must be"),
    ],
    ids=["invalid-type", "invalid-mode", "invalid-probe-size"],
)
def test_quantize_config_rejects_invalid_meta_p2p(policy, message):
    payload = QuantizeConfig(offload=OffloadConfig(enabled=False)).to_dict()
    payload["meta"]["p2p"] = policy

    with pytest.raises(ValueError, match=message):
        QuantizeConfig.from_quant_config(payload)
