# GPU=-1
"""AWQ `zero_point`/`sym` export and reload rules (#6168)."""

import json

import pytest

from gptqmodel.quantization.config import FORMAT, METHOD, QuantizeConfig


def test_awq_zero_point_load_normalization():
    payload = {
        "bits": 4,
        "group_size": 128,
        "quant_method": "awq",
        "format": "gemm",
        "zero_point": True,
    }

    cfg = QuantizeConfig.from_quant_config(payload)

    assert cfg.sym is False


def test_awq_legacy_symmetric_checkpoint_without_sym_still_loads():
    """Checkpoints written before #6168 only carry `zero_point: false`."""

    payload = {
        "bits": 4,
        "group_size": 128,
        "quant_method": "awq",
        "format": "gemm",
        "zero_point": False,
    }

    cfg = QuantizeConfig.from_quant_config(payload)

    assert cfg.sym is True


@pytest.mark.parametrize("sym_first", [True, False], ids=["sym-first", "zero-point-first"])
def test_awq_explicit_sym_wins_over_zero_point(sym_first):
    payload = {
        "bits": 4,
        "group_size": 128,
        "quant_method": "awq",
        "format": "gemm",
    }
    if sym_first:
        payload["sym"] = True
        payload["zero_point"] = True
    else:
        payload["zero_point"] = True
        payload["sym"] = True

    cfg = QuantizeConfig.from_quant_config(payload)

    assert cfg.sym is True


def test_awq_missing_desc_act_defaults_to_false():
    payload = {
        "bits": 4,
        "group_size": 128,
        "quant_method": "awq",
        "format": "gemm",
        "zero_point": True,
    }

    cfg = QuantizeConfig.from_quant_config(payload)

    assert cfg.desc_act is False


def test_awq_to_dict_uses_zero_point():
    cfg = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, sym=False)
    payload = cfg.to_dict()

    assert payload["zero_point"] is True
    assert payload.get("sym") is False


def test_awq_default_config_advertises_stored_zero_points():
    """Symmetric AWQ still stores midpoint zero points in `qzeros` (#6168)."""

    payload = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM).to_dict()

    assert payload["zero_point"] is True
    assert payload["sym"] is True


@pytest.mark.parametrize(
    "format_value",
    [FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ],
    ids=lambda value: value.value,
)
def test_awq_layouts_advertise_stored_zero_points(format_value):
    """Every AWQ layout writes a zeros tensor, symmetric or not."""

    payload = QuantizeConfig(
        quant_method=METHOD.AWQ,
        format=format_value,
        bits=4,
        group_size=128,
    ).to_dict()

    assert payload["zero_point"] is True
    assert payload["sym"] is True


def test_awq_symmetric_config_round_trips_through_sorted_config_json():
    """`config.json` is sorted, so `sym` arrives before `zero_point`."""

    payload = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM).to_dict()
    sorted_payload = json.loads(json.dumps(payload, sort_keys=True))

    for restored in (
        QuantizeConfig.from_quant_config(sorted_payload),
        QuantizeConfig(**sorted_payload),
    ):
        assert restored.sym is True
        assert restored.to_dict()["zero_point"] is True
        assert restored.to_dict()["sym"] is True


def test_awq_checkpoint_config_json_round_trips_through_the_loader(tmp_path):
    """The writer embeds a sorted `quantization_config` in `config.json`."""

    payload = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM).to_dict()
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization_config": payload}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    restored = QuantizeConfig.from_pretrained(str(tmp_path))

    assert restored.sym is True
    assert restored.to_dict()["zero_point"] is True


def test_awq_save_pretrained_writes_stored_zero_points(tmp_path):
    """`quantize_config.json` is the second copy vLLM/AutoAWQ readers use."""

    QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM).save_pretrained(str(tmp_path))

    on_disk = json.loads((tmp_path / "quantize_config.json").read_text(encoding="utf-8"))
    assert on_disk["zero_point"] is True
    assert on_disk["sym"] is True
    assert QuantizeConfig.from_pretrained(str(tmp_path)).sym is True


def test_awq_default_config_is_zero_point_for_transformers():
    from transformers.utils.quantization_config import AwqConfig

    payload = json.loads(json.dumps(QuantizeConfig(
        quant_method=METHOD.AWQ,
        format=FORMAT.GEMM,
    ).to_dict()))

    assert AwqConfig.from_dict(payload).zero_point is True


def test_gptq_to_dict_uses_sym():
    cfg = QuantizeConfig(quant_method=METHOD.GPTQ, format=FORMAT.GPTQ, sym=False)
    payload = cfg.to_dict()

    assert payload["sym"] is False
    assert "zero_point" not in payload
