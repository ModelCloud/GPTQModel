"""Native mul1 half-bit rates and integer EXL3 checkpoint compatibility."""

import json
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.looper.exllamav3_processor import EXL3Processor, clone_exllamav3_config_for_module
from gptqmodel.quantization.config import EXL3Config, QuantizeConfig


@pytest.mark.parametrize("bits", [1.5, 2.5, 3.5, "2.5"])
def test_mul1_native_half_rate_survives_checkpoint_config(bits):
    qc = EXL3Config(bits=bits, codebook="mul1", offload=OffloadConfig(enabled=False))
    assert qc.runtime_bits == float(bits)
    payload = qc.to_dict()
    assert payload["bits"] == float(bits)
    restored = QuantizeConfig.from_quant_config(payload)
    assert restored.runtime_bits == float(bits)
    assert restored.codebook == "mul1"


def test_half_rate_survives_head_and_dynamic_resolution():
    projection = "model.layers.0.mlp.down_proj"
    cfg = EXL3Config(
        bits=2.5,
        head_bits="3.5",
        codebook="mul1",
        dynamic={projection: {"bits": "1.5"}},
        offload=OffloadConfig(enabled=False),
    )
    restored = QuantizeConfig.from_quant_config(cfg.to_dict())
    assert restored.head_bits == 3.5
    processor = object.__new__(EXL3Processor)
    processor.lm_head_name = "lm_head"
    for name, rate in [(projection, 1.5), ("model.layers.0.mlp.up_proj", 2.5), ("lm_head", 3.5)]:
        resolved = clone_exllamav3_config_for_module(restored, name)
        module = SimpleNamespace(name=name, full_name=name)
        args = processor._build_quant_args(module, resolved, torch.device("cuda:0"))
        assert args["K"] == rate
        assert args["mul1"] is True


def test_dynamic_half_rate_can_select_its_own_codebook():
    projection = "model.layers.0.mlp.down_proj"
    cfg = EXL3Config(
        bits=2,
        codebook="mcg",
        dynamic={projection: {"bits": 2.5, "codebook": "mul1"}},
        offload=OffloadConfig(enabled=False),
    )
    resolved = clone_exllamav3_config_for_module(cfg, projection)
    assert (resolved.runtime_bits, resolved.codebook) == (2.5, "mul1")
    assert (cfg.runtime_bits, cfg.codebook) == (2, "mcg")


@pytest.mark.parametrize("bits", [2.5, 3, 3.5])
def test_q4nx_recipe_reaches_projection_quantizer_after_config_round_trip(bits):
    defaults = QuantizeConfig.from_quant_config(EXL3Config(bits=bits, codebook="q4nx").to_dict())
    assert defaults.runtime_bits == bits and defaults.codebook == "q4nx"

    projection = "model.layers.0.mlp.experts.0.down_proj"
    cfg = EXL3Config(
        bits=4,
        head_bits=6,
        dynamic={
            projection: {"bits": bits, "codebook": " Q4NX "},
            "model.layers.0.self_attn.q_proj": {"bits": 4},
        },
        offload=OffloadConfig(enabled=False),
    )
    restored = QuantizeConfig.from_quant_config(cfg.to_dict())
    resolved = clone_exllamav3_config_for_module(restored, projection)
    processor = object.__new__(EXL3Processor)
    processor.lm_head_name = "lm_head"
    args = processor._build_quant_args(
        SimpleNamespace(name=projection, full_name=projection), resolved, torch.device("cuda:0"),
    )
    assert args["K"] == bits
    assert args["q4nx"] is True
    assert not {"mcg", "mul1"} & args.keys()
    assert restored.codebook == "mcg"


@pytest.mark.parametrize("lm_head_name", ["lm_head", "transformer.output_layer"])
@pytest.mark.parametrize(("head_override", "expected_bits"), [({}, 6), ({"head_bits": 5}, 5)])
def test_head_rate_uses_its_dynamic_codebook_after_config_round_trip(lm_head_name, head_override, expected_bits):
    cfg = EXL3Config(
        bits=3.5,
        codebook="q4nx",
        lm_head=True,
        head_bits="6",
        dynamic={lm_head_name: {"bits": 4, "codebook": " MCG ", **head_override}},
        offload=OffloadConfig(enabled=False),
    )
    restored = QuantizeConfig.from_quant_config(cfg.to_dict())
    assert restored.head_bits == 6
    processor = object.__new__(EXL3Processor)
    processor.lm_head_name = lm_head_name
    device = torch.device("cuda:0")

    head = clone_exllamav3_config_for_module(restored, lm_head_name, lm_head_name=lm_head_name)
    head_args = processor._build_quant_args(
        SimpleNamespace(name=lm_head_name.rsplit(".", 1)[-1], full_name=lm_head_name), head, device,
    )
    assert head_args["K"] == expected_bits
    assert head_args["mcg"] is True
    assert "q4nx" not in head_args

    projection_name = "model.layers.0.mlp.down_proj"
    projection = clone_exllamav3_config_for_module(restored, projection_name, lm_head_name=lm_head_name)
    projection_args = processor._build_quant_args(
        SimpleNamespace(name="down_proj", full_name=projection_name), projection, device,
    )
    assert projection_args["K"] == 3.5
    assert projection_args["q4nx"] is True
    assert "mcg" not in projection_args


def test_head_rate_is_checked_when_dynamic_codebook_does_not_match_head():
    cfg = EXL3Config(
        bits=3.5,
        codebook="q4nx",
        lm_head=True,
        head_bits=6,
        dynamic={"not_the_head": {"bits": 4, "codebook": "mcg"}},
        offload=OffloadConfig(enabled=False),
    )
    with pytest.raises(ValueError, match=r"q4nx supports.*head_bits=6"):
        clone_exllamav3_config_for_module(cfg, "lm_head")


def test_head_bits_enables_lm_head_quantization():
    cfg = EXL3Config(bits=4.0, head_bits=6, offload=OffloadConfig(enabled=False))

    # `head_bits` is the EXL3 request to quantize the output head. The looper
    # only visits the head when `lm_head` is true, so the rate must not be
    # accepted, logged, and serialized while the head stays dense (#6224).
    assert cfg.lm_head is True
    payload = cfg.to_dict()
    assert payload["lm_head"] is True
    assert payload["head_bits"] == 6

    restored = QuantizeConfig.from_quant_config(payload)
    assert restored.lm_head is True
    assert restored.head_bits == 6


def test_head_bits_respects_an_explicit_lm_head_false():
    cfg = EXL3Config(
        bits=4.0,
        head_bits=6,
        lm_head=False,
        offload=OffloadConfig(enabled=False),
    )

    # An explicit opt-out wins over the implied request. A tied-head run
    # records `lm_head=False` with its `head_bits`, so reloading that
    # checkpoint must not claim a packed head that was never written (#6347).
    assert cfg.lm_head is False
    assert cfg.head_bits == 6


def test_head_bits_absent_does_not_enable_lm_head_quantization():
    cfg = EXL3Config(
        bits=4.0,
        lm_head=False,
        offload=OffloadConfig(enabled=False),
    )

    assert cfg.head_bits is None
    assert cfg.lm_head is False
    payload = cfg.to_dict()
    assert payload["lm_head"] is False
    assert payload.get("head_bits") is None


def test_injected_gptq_lm_head_dynamic_rule_loads_for_exl3():
    payload = {
        "bits": 4,
        "head_bits": 6,
        "lm_head": True,
        "method": "exl3",
        "format": "exl3",
        "dynamic": {
            "lm_head": {
                "bits": 8,
                "group_size": 32,
                "sym": True,
                "desc_act": False,
                "mse": 2.4,
            }
        },
    }

    cfg = QuantizeConfig.from_quant_config(payload)

    assert isinstance(cfg, EXL3Config)
    assert cfg.lm_head is True
    assert cfg.head_bits == 6
    assert cfg.dynamic == {"lm_head": {"bits": 8}}


def test_exl3_save_load_save_drops_injected_lm_head_group_size(tmp_path):
    cfg = EXL3Config(
        bits=4,
        head_bits=6,
        offload=OffloadConfig(enabled=False),
    )
    # ModuleLooper._loop_impl injects this GPTQ-style rule after construction
    # when lm_head is enabled, so it bypasses __post_init__ normalization.
    cfg.dynamic = {
        "lm_head": {
            "bits": 8,
            "group_size": 32,
            "sym": True,
            "desc_act": False,
            "mse": 2.4,
        }
    }
    first_save = cfg.to_dict()
    assert first_save["dynamic"] == {"lm_head": {"bits": 8}}

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"quantization_config": first_save}),
        encoding="utf-8",
    )
    restored = QuantizeConfig.load(str(checkpoint))
    second_save = restored.to_dict()

    assert second_save["dynamic"] == {"lm_head": {"bits": 8}}
    assert second_save["lm_head"] is True
    assert second_save["head_bits"] == 6
    assert "group_size" not in second_save["dynamic"]["lm_head"]
    assert "sym" not in second_save["dynamic"]["lm_head"]
    assert "desc_act" not in second_save["dynamic"]["lm_head"]
    assert "mse" not in second_save["dynamic"]["lm_head"]

    second_dir = tmp_path / "second"
    second_dir.mkdir()
    restored.save(str(second_dir))
    saved_payload = json.loads(
        (second_dir / "quantize_config.json").read_text(encoding="utf-8")
    )
    assert saved_payload["dynamic"] == {"lm_head": {"bits": 8}}
    assert "group_size" not in saved_payload["dynamic"]["lm_head"]


def test_exl3_dynamic_unknown_option_still_raises_after_sanitizing():
    with pytest.raises(TypeError, match=r"unknown `dynamic\['lm_head'\]` key"):
        EXL3Config(
            bits=4,
            dynamic={"lm_head": {"bits": 8, "not_an_exl3_option": 1}},
        )


def test_exl3_dynamic_invalid_bits_still_raises_after_sanitizing():
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(
            bits=4,
            dynamic={"lm_head": {"bits": 4.5, "group_size": 32}},
        )


@pytest.mark.parametrize("bits", [1.5, 2, 4, 7])
def test_q4nx_rejects_other_rates_in_global_and_dynamic_config(bits):
    with pytest.raises(ValueError, match="q4nx.*2.5.*3.0"):
        EXL3Config(bits=bits, codebook="q4nx")
    with pytest.raises(ValueError, match="q4nx.*2.5.*3.0"):
        EXL3Config(bits=4, dynamic={"down_proj": {"codebook": "q4nx", "bits": bits}})


@pytest.mark.parametrize("bits,codebook", [(2.5, "3inst"), (2.25, "mul1"), (4.5, "mul1")])
def test_unsupported_rate_and_codebook_pairs_are_rejected(bits, codebook):
    with pytest.raises(ValueError, match="Native half-bit rates"):
        EXL3Config(bits=bits, codebook=codebook, offload=OffloadConfig(enabled=False))


@pytest.mark.parametrize("bits", [2.5, 2.25, 3.5, 7.75, "2.5"])
def test_fractional_bits_is_rejected(bits):
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=bits)


def test_the_error_names_the_width_that_would_have_been_used():
    with pytest.raises(ValueError) as excinfo:
        EXL3Config(bits=2.5)

    message = str(excinfo.value)
    # 2.5 used to floor to 2, so the message has to say what the request would
    # have silently become rather than only that it is invalid.
    assert "2.5" in message
    assert "2 bpw" in message
    assert "dynamic" in message


@pytest.mark.parametrize("bits", [1, 2, 2.0, 3.0, 4, 8])
def test_integer_bits_is_accepted(bits):
    qc = EXL3Config(bits=bits)

    assert qc.bits == float(bits)
    assert qc.runtime_bits == int(bits)


def test_fractional_head_bits_is_rejected():
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=3, head_bits=4.5)


def test_fractional_dynamic_width_is_rejected():
    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(
            bits=3,
            dynamic={"model.layers.0.mlp.down_proj": {"bits": 2.5}},
        )


def test_integer_dynamic_map_expresses_a_fractional_average():
    qc = EXL3Config(
        bits=4,
        dynamic={
            "model.layers.0.mlp.down_proj": {"bits": 2},
            "model.layers.1.mlp.down_proj": {"bits": 3},
        },
    )

    # The global field is only the fallback for modules the map does not name.
    assert qc.runtime_bits == 4
    assert qc.dynamic_get("model.layers.0.mlp.down_proj", "bits") == 2.0
    assert qc.dynamic_get("model.layers.1.mlp.down_proj", "bits") == 3.0
    assert qc.to_dict()["bits"] == 4.0
