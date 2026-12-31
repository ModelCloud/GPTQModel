# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""FEED calibration configuration, validation, and checkpoint provenance."""

from __future__ import annotations

import pytest

from gptqmodel import (
    EBSSConfig,
    FeedConfig,
    GPTQConfig,
    MoEQuantConfig,
    QuantizeConfig,
)
from gptqmodel.quantization import (
    METHOD,
    GSQConfig,
    GSQTrainingConfig,
    LPCDConfig,
    QEPConfig,
    TensorParallelPadderConfig,
)
from gptqmodel.quantization.config import (
    ExpertsRoutingBypass,
    ExpertsRoutingOverride,
    MoEConfig,
)


pytestmark = [pytest.mark.cpu]


def test_feed_config_validation_and_defaults():
    config = FeedConfig(tau=64)
    assert config.tau == 64
    assert config.chunk_rows == 2048
    assert config.reject_target_miss is False
    assert config.to_dict() == {
        "tau": 64,
        "chunk_rows": 2048,
        "reject_target_miss": False,
    }
    assert FeedConfig(tau=None).tau is None
    assert FeedConfig(tau=0).tau == 0

    with pytest.raises(TypeError):
        FeedConfig()
    for tau in (True, -1, 1.5, "64"):
        with pytest.raises(ValueError, match="tau"):
            FeedConfig(tau=tau)
    for chunk_rows in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="chunk_rows"):
            FeedConfig(tau=64, chunk_rows=chunk_rows)
    for reject in (0, "false", None):
        with pytest.raises(TypeError, match="reject_target_miss"):
            FeedConfig(tau=64, reject_target_miss=reject)


def test_feed_config_accepts_mapping_and_rejects_bool():
    config = GPTQConfig(
        bits=4,
        group_size=128,
        feed={"tau": 64, "chunk_rows": 512, "reject_target_miss": True},
    )
    assert config.feed == FeedConfig(tau=64, chunk_rows=512, reject_target_miss=True)
    assert config.is_quantized_by_feed() is True
    assert GPTQConfig(bits=4, group_size=128).is_quantized_by_feed() is False

    for invalid in (True, False, "feed", 64):
        with pytest.raises(TypeError, match="feed"):
            GPTQConfig(bits=4, group_size=128, feed=invalid)


def test_feed_roundtrip_and_checkpoint_provenance():
    config = GPTQConfig(
        bits=4,
        group_size=128,
        feed=FeedConfig(tau=64, chunk_rows=512, reject_target_miss=True),
    )
    payload = config.to_dict()
    assert payload["meta"]["feed"] == {
        "tau": 64,
        "chunk_rows": 512,
        "reject_target_miss": True,
    }

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, GPTQConfig)
    assert reloaded.feed == config.feed
    assert reloaded.is_quantized_by_feed() is True

    rebuilt = QuantizeConfig.from_quant_config(payload)
    assert isinstance(rebuilt, GPTQConfig)
    assert rebuilt.feed == config.feed
    assert rebuilt.is_quantized_by_feed() is True


def test_feed_allows_ebss_and_rejects_agq():
    config = GPTQConfig(
        bits=4,
        group_size=128,
        feed=FeedConfig(tau=None),
        moequant=MoEQuantConfig(
            agq=False,
            ebss=EBSSConfig(num_sentences=1, seq_len=8, width=1),
        ),
    )
    assert config.feed.tau is None
    assert config.moequant.ebss is not None

    with pytest.raises(ValueError, match="agq"):
        GPTQConfig(
            bits=4,
            group_size=128,
            feed=FeedConfig(tau=64),
            moequant=MoEQuantConfig(),
        )


def test_feed_rejects_conflicting_gptq_options():
    cases = (
        ("desc_act", True, "desc_act"),
        ("gptaq", True, "gptaq"),
        ("foem", True, "foem"),
        ("rescomp", True, "rescomp"),
        ("g2ptq", True, "g2ptq"),
        ("jointq", True, "jointq"),
        ("magr", True, "magr"),
        ("qronos", True, "qronos"),
        ("drq", True, "drq"),
        ("qep", QEPConfig(), "qep"),
        ("lpcd", LPCDConfig(), "lpcd"),
        ("gsq", GSQConfig(enabled=True), "GSQ"),
        ("gsq_training", GSQTrainingConfig(enabled=True), "GSQ"),
        ("mock_quantization", True, "mock_quantization"),
        ("activation", "w4afp8", "activation"),
        ("preprocessors", [TensorParallelPadderConfig()], "preprocessors"),
    )
    for name, value, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            GPTQConfig(
                bits=4,
                group_size=128,
                feed=FeedConfig(tau=64),
                **{name: value},
            )


def test_feed_requires_native_moe_routing():
    with pytest.raises(ValueError, match="native MoE routing"):
        GPTQConfig(
            bits=4,
            group_size=128,
            feed=FeedConfig(tau=64),
            moe=MoEConfig(routing=ExpertsRoutingBypass()),
        )
    with pytest.raises(ValueError, match="native MoE routing"):
        GPTQConfig(
            bits=4,
            group_size=128,
            feed=FeedConfig(tau=64),
            moe=MoEConfig(routing=ExpertsRoutingOverride()),
        )


def test_feed_is_run_level_only():
    with pytest.raises(ValueError, match="per-module"):
        GPTQConfig(
            bits=4,
            group_size=128,
            feed=FeedConfig(tau=64),
            dynamic={"model.layers.0": {"feed": {"tau": 64}}},
        )


def test_feed_rejects_per_module_solver_or_ordering_overrides():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    gptaq = GPTQConfig(
        bits=4,
        group_size=128,
        feed=FeedConfig(tau=64),
        dynamic={"model.layers.0": {"gptaq": True}},
    )
    with pytest.raises(ValueError, match="gptaq"):
        clone_gptq_config_for_module(gptaq, "model.layers.0.self_attn.q_proj")

    drq = GPTQConfig(
        feed=FeedConfig(tau=64),
        dynamic={"model.layers.0": {"drq": True}},
    )
    with pytest.raises(ValueError, match="drq"):
        clone_gptq_config_for_module(drq, "model.layers.0.self_attn.q")

    desc_act = GPTQConfig(
        bits=4,
        group_size=128,
        feed=FeedConfig(tau=64),
        dynamic={"model.layers.0": {"desc_act": True}},
    )
    with pytest.raises(ValueError, match="desc_act"):
        clone_gptq_config_for_module(desc_act, "model.layers.0.self_attn.q_proj")


@pytest.mark.parametrize("method", [METHOD.ADMMQ, METHOD.QQQ, METHOD.AWQ])
def test_feed_rejected_for_non_gptq_methods(method):
    with pytest.raises(ValueError, match="feed"):
        QuantizeConfig(
            bits=4,
            group_size=128,
            method=method,
            feed=FeedConfig(tau=62),
        )
