# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel.quantization import config as config_module
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    AWQConfig,
    BaseQuantizeConfig,
    BitsAndBytesConfig,
    FP8Config,
    GGUFBits,
    GGUFConfig,
    GPTQConfig,
    QuantizeConfig,
    RTNConfig,
    SmoothMAD,
    SpQRConfig,
    WeightOnlyConfig,
)
from gptqmodel.quantization.dtype import available_float8_dtype_names


def _fp8_alias_cases():
    cases = [
        ("e4m3", "float8_e4m3fn"),
        ("e5m2", "float8_e5m2"),
        ("e4m3fnuz", "float8_e4m3fnuz"),
        ("e5m2fnuz", "float8_e5m2fnuz"),
        ("e8m0", "float8_e8m0fnu"),
        ("float8_e8m0", "float8_e8m0fnu"),
    ]
    available = set(available_float8_dtype_names())
    return [(alias, expected) for alias, expected in cases if expected in available]


def test_quantize_config_dispatches_gptq_by_default():
    cfg = QuantizeConfig()

    assert isinstance(cfg, GPTQConfig)
    assert cfg.method == METHOD.GPTQ
    assert cfg.format == FORMAT.GPTQ


@pytest.mark.parametrize("config_class,method", [(AWQConfig, METHOD.AWQ), (GPTQConfig, METHOD.GPTQ)])
def test_bitblas_export_preserves_quantization_family(config_class, method):
    config = config_class(format=FORMAT.BITBLAS)
    assert config.export_quant_method() == method


def test_quantize_config_dispatches_awq_constructor():
    cfg = QuantizeConfig(method=METHOD.AWQ, format=FORMAT.GEMM, sym=False)

    assert isinstance(cfg, AWQConfig)
    assert isinstance(cfg, QuantizeConfig)
    assert cfg.method == METHOD.AWQ
    assert cfg.format == FORMAT.GEMM
    assert cfg.sym is False


def test_awq_method_alone_uses_default_format():
    cfg = QuantizeConfig(method=METHOD.AWQ)
    assert isinstance(cfg, AWQConfig)
    assert cfg.format == FORMAT.GEMM


@pytest.mark.parametrize("method,fmt", [
    ("gptq", "gemm"), ("gptq", "gemv"), ("awq", "gptq"),
    ("exl3", "fp8"), ("paro", "bitsandbytes"), ("paro", "gptq"),
])
def test_explicit_selectors_cannot_change_the_requested_recipe(method, fmt):
    with pytest.raises(ValueError, match="format"):
        QuantizeConfig(method=method, format=fmt)


def test_explicit_awq_format_is_also_checked_on_concrete_class():
    with pytest.raises(ValueError, match="format"):
        AWQConfig(format=FORMAT.GPTQ)


def test_awq_checkpoint_normalizes_old_format_marker():
    cfg = QuantizeConfig.from_quant_config({"quant_method": "awq", "format": "gptq", "bits": 4})
    assert isinstance(cfg, AWQConfig)
    assert cfg.format == FORMAT.GEMM


def test_quantize_config_dispatches_awq_from_format_without_explicit_method():
    cfg = QuantizeConfig(format=FORMAT.GEMM, sym=False)

    assert isinstance(cfg, AWQConfig)
    assert cfg.method == METHOD.AWQ
    assert cfg.format == FORMAT.GEMM
    assert cfg.sym is False


@pytest.mark.parametrize("name,value", [("act_group_aware", True), ("damp_percent", 0.05)])
def test_awq_rejects_gptq_only_kwargs(name, value):
    with pytest.raises(TypeError, match=f"AWQConfig.*{name}"):
        QuantizeConfig(method=METHOD.AWQ, format=FORMAT.GEMM, sym=False, **{name: value})


def test_quantize_config_rejects_unknown_constructor_kwargs_with_suggestion():
    with pytest.raises(TypeError, match="damp_percnt.*damp_percent"):
        QuantizeConfig(bits=4, damp_percnt=0.1)


@pytest.mark.parametrize("static_groups", [True, False])
def test_factory_rejects_foreign_method_options_even_at_defaults(static_groups):
    with pytest.raises(TypeError, match="AWQConfig.*gptaq.*static_groups"):
        QuantizeConfig(method=METHOD.AWQ, format=FORMAT.GEMM, static_groups=static_groups, gptaq=True)


def test_checkpoint_reader_filters_foreign_method_options():
    payload = {"quant_method": "awq", "format": "gemm", "bits": 4, "static_groups": True}
    cfg = QuantizeConfig.from_quant_config(payload)
    assert isinstance(cfg, AWQConfig)
    assert not hasattr(cfg, "static_groups")
    assert payload["static_groups"] is True


def test_from_quant_config_remains_lenient_for_legacy_checkpoint_json():
    cfg = GPTQConfig.from_quant_config(
        {
            "bits": 4,
            "group_size": 128,
            "damp_percnt": 0.1,
            "legacy_unknown_key": True,
        }
    )

    assert isinstance(cfg, GPTQConfig)
    assert cfg.damp_percent == 0.05


def test_quantize_config_rejects_is_marlin_format_constructor_arg():
    with pytest.raises(TypeError, match="is_marlin_format"):
        QuantizeConfig(is_marlin_format=True)


def test_quantize_config_rejects_is_marlin_format_in_serialized_payload():
    with pytest.raises(ValueError, match="is_marlin_format"):
        QuantizeConfig.from_quant_config(
            {
                "bits": 4,
                "is_marlin_format": True,
            }
        )


def test_quantize_config_accepts_is_marlin_format_false():
    payload = {
        "bits": 4,
        "group_size": 128,
        "desc_act": True,
        "sym": True,
        "quant_method": "gptq",
        "is_marlin_format": False,
    }

    cfg = QuantizeConfig.from_quant_config(payload)
    assert isinstance(cfg, GPTQConfig)
    assert cfg.format == FORMAT.GPTQ

    with pytest.raises(TypeError, match="is_marlin_format"):
        QuantizeConfig(bits=4, is_marlin_format=False)


def test_quantize_config_normalizes_string_bits_and_null_sym():
    cfg = QuantizeConfig.from_quant_config(
        {
            "bits": "4",
            "group_size": 128,
            "desc_act": False,
            "sym": None,
            "quant_method": "gptq",
        }
    )

    assert cfg.bits == 4
    assert cfg.sym is True


def test_quantize_config_dispatches_rtn_constructor():
    cfg = QuantizeConfig(weight_only=WeightOnlyConfig(smooth=SmoothMAD(k=2.0)))

    assert isinstance(cfg, BaseQuantizeConfig)
    assert isinstance(cfg, RTNConfig)
    assert not isinstance(cfg, GPTQConfig)
    assert cfg.uses_weight_only_lifecycle() is True
    assert cfg.smooth is not None
    assert cfg.export_quant_method() == METHOD.GPTQ


def test_quantize_config_dispatches_rtn_awq_export_constructor():
    cfg = QuantizeConfig(
        format=FORMAT.GEMM,
        weight_only=WeightOnlyConfig(smooth=SmoothMAD(k=2.0)),
    )

    assert isinstance(cfg, RTNConfig)
    assert cfg.format == FORMAT.GEMM
    assert cfg.export_quant_method() == METHOD.AWQ


def test_quantize_config_dispatches_rtn_gguf_export_constructor():
    cfg = QuantizeConfig(
        format=FORMAT.GGUF,
    )

    assert isinstance(cfg, GGUFConfig)
    assert cfg.method == METHOD.GGUF
    assert cfg.format == "q_0"
    assert cfg.bits == 4
    assert isinstance(cfg.runtime_bits, GGUFBits)
    assert cfg.runtime_bits == "q4_0"
    assert cfg.runtime_bits.bits == 4
    assert cfg.runtime_bits.version == "q"
    assert cfg.runtime_bits.variant == "0"
    assert cfg.export_quant_method() == METHOD.GGUF


def test_quantize_config_dispatches_rtn_from_gguf_weight_only_method():
    cfg = QuantizeConfig(
        weight_only=WeightOnlyConfig(method="gguf", smooth=SmoothMAD(k=1.5)),
    )

    assert isinstance(cfg, GGUFConfig)
    assert cfg.method == METHOD.GGUF
    assert cfg.format == "q_0"
    assert cfg.bits == 4
    assert isinstance(cfg.runtime_bits, GGUFBits)
    assert cfg.runtime_bits == "q4_0"
    assert cfg.runtime_bits.bits == 4
    assert cfg.runtime_bits.variant == "0"
    assert cfg.export_quant_method() == METHOD.GGUF


def test_quantize_config_dispatches_rtn_from_gguf_weight_only_method_preserving_qtype():
    cfg = QuantizeConfig(
        bits="q5_k_m",
        weight_only=WeightOnlyConfig(method="gguf"),
    )

    assert isinstance(cfg, GGUFConfig)
    assert cfg.method == METHOD.GGUF
    assert cfg.bits == 5
    assert isinstance(cfg.runtime_bits, GGUFBits)
    assert cfg.runtime_bits == "q5_k_m"
    assert cfg.runtime_bits.bits == 5
    assert cfg.runtime_bits.version == "q"
    assert cfg.runtime_bits.variant == "k"
    assert cfg.runtime_bits.quality == "m"
    assert cfg.format == "q_k_m"
    assert cfg.export_quant_method() == METHOD.GGUF


def test_quantize_config_dispatches_fp8_constructor():
    cfg = QuantizeConfig(
        method=METHOD.FP8,
        format="float8_e5m2",
        weight_scale_method="row",
    )

    assert isinstance(cfg, FP8Config)
    assert cfg.method == METHOD.FP8
    assert cfg.format == "float8_e5m2"
    assert cfg.weight_scale_method == "row"
    assert cfg.uses_weight_only_lifecycle() is True


def test_quantize_config_rejects_fp8_from_weight_only_method():
    """Weight-only FP8 export was removed; FP8 is load-only."""

    with pytest.raises(ValueError, match="weight-only FP8 export was removed"):
        QuantizeConfig(
            weight_only=WeightOnlyConfig(method="fp8", smooth=SmoothMAD(k=1.5)),
            weight_scale_method="block",
            weight_block_size=[128, 128],
        )


@pytest.mark.parametrize(("format_value", "expected"), _fp8_alias_cases())
def test_quantize_config_normalizes_all_supported_fp8_aliases(format_value: str, expected: str):
    cfg = QuantizeConfig(
        method=METHOD.FP8,
        format=format_value,
    )

    assert isinstance(cfg, FP8Config)
    assert cfg.format == expected


def test_quantize_config_dispatches_bitsandbytes_constructor():
    cfg = QuantizeConfig(
        method=METHOD.BITSANDBYTES,
        bits=8,
    )

    assert isinstance(cfg, BitsAndBytesConfig)
    assert cfg.method == METHOD.BITSANDBYTES
    assert cfg.format == "int8"
    assert cfg.bits == 8
    assert cfg.uses_weight_only_lifecycle() is True


def test_quantize_config_dispatches_bitsandbytes_from_weight_only_method():
    cfg = QuantizeConfig(
        bits=4,
        weight_only=WeightOnlyConfig(method="bitsandbytes", smooth=SmoothMAD(k=1.25)),
        format="nf4",
        block_size=128,
        compress_statistics=False,
    )

    assert isinstance(cfg, BitsAndBytesConfig)
    assert cfg.method == METHOD.BITSANDBYTES
    assert cfg.format == "nf4"
    assert cfg.bits == 4
    assert cfg.block_size == 128
    assert cfg.compress_statistics is False
    assert cfg.smooth is not None


def test_quantize_config_dispatches_gptq_marlin_constructor():
    cfg = QuantizeConfig(method=METHOD.GPTQ, format=FORMAT.MARLIN)

    assert isinstance(cfg, GPTQConfig)
    assert cfg.export_quant_method() == METHOD.GPTQ


def test_quantize_config_dispatches_spqr_constructor():
    cfg = QuantizeConfig(
        method=METHOD.SPQR,
        bits=3,
        group_size=16,
        row_group_size=16,
        outlier_relative_threshold=0.35,
        simplified_outliers=True,
        layout_version="spqr-v1",
        desc_act=False,
        sym=False,
    )

    assert isinstance(cfg, SpQRConfig)
    assert cfg.method is METHOD.SPQR
    assert cfg.method == METHOD.SPQR
    assert cfg.format is FORMAT.SPQR
    assert cfg.bits == 3
    assert cfg.group_size == 16
    assert cfg.row_group_size == 16
    assert cfg.outlier_relative_threshold == pytest.approx(0.35)
    assert cfg.simplified_outliers is True
    assert cfg.layout_version == "spqr-v1"
    assert cfg.desc_act is False
    assert cfg.sym is False
    init_kwargs = cfg.quant_linear_init_kwargs()
    assert init_kwargs["row_group_size"] == 16
    assert init_kwargs["layout_version"] == "spqr-v1"


def test_from_quant_config_dispatches_awq_and_loads_zero_point():
    cfg = QuantizeConfig.from_quant_config(
        {
            "bits": 4,
            "group_size": 128,
            "quant_method": "awq",
            "format": "gemm",
            "zero_point": True,
        }
    )

    assert isinstance(cfg, AWQConfig)
    assert cfg.sym is False


@pytest.mark.parametrize(
    ("version", "expected_format", "expected_pack_dtype"),
    [
        ("gemm", FORMAT.GEMM, torch.int32),
        ("gemv", FORMAT.GEMV, torch.int32),
        ("gemv_fast", FORMAT.GEMV_FAST, torch.int16),
    ],
)
def test_autoawq_version_defaults_the_layout_pack_dtype(
    version, expected_format, expected_pack_dtype
):
    """#6181: the AutoAWQ ``version`` path must default GEMV_FAST to int16."""

    cfg = QuantizeConfig.from_quant_config(
        {
            "bits": 4,
            "group_size": 128,
            "quant_method": "awq",
            "version": version,
            "zero_point": True,
        }
    )

    assert isinstance(cfg, AWQConfig)
    assert cfg.format == expected_format
    assert cfg.pack_dtype == expected_pack_dtype


def test_autoawq_gemv_fast_keeps_an_explicit_pack_dtype():
    cfg = QuantizeConfig.from_quant_config(
        {
            "bits": 4,
            "group_size": 128,
            "quant_method": "awq",
            "version": "gemv_fast",
            "zero_point": True,
            "pack_dtype": "int32",
        }
    )

    assert cfg.pack_dtype == torch.int32


@pytest.mark.parametrize(
    ("payload", "expected_config_type", "expected_method", "expected_format", "expected_pack_dtype"),
    [
        (
            {
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "desc_act": False,
                "method": "gptq",
                "quant_method": "gptq",
                "format": "gptq_v2",
                "checkpoint_format": "gptq_v2",
                "version": "gemm",
            },
            GPTQConfig,
            METHOD.GPTQ,
            FORMAT.GPTQ_V2,
            torch.int32,
        ),
        (
            {
                "bits": 4,
                "group_size": 128,
                "sym": False,
                "desc_act": False,
                "method": "awq",
                "quant_method": "awq",
                "format": "gemv_fast",
                "checkpoint_format": "gemv_fast",
                "version": "gemm",
            },
            AWQConfig,
            METHOD.AWQ,
            FORMAT.GEMV_FAST,
            torch.int16,
        ),
    ],
    ids=("gptq_v2", "gemv_fast"),
)
def test_canonical_format_wins_legacy_version_regardless_of_key_order(
    tmp_path,
    payload,
    expected_config_type,
    expected_method,
    expected_format,
    expected_pack_dtype,
):
    version_first = {
        "version": payload["version"],
        **{key: value for key, value in payload.items() if key != "version"},
    }

    for values in (
        version_first,
        {key: payload[key] for key in sorted(payload)},
    ):
        cfg = QuantizeConfig.from_quant_config(values)
        assert isinstance(cfg, expected_config_type)
        assert cfg.method == expected_method
        assert cfg.format == expected_format
        assert cfg.pack_dtype == expected_pack_dtype

    with open(tmp_path / "quantize_config.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)

    cfg = QuantizeConfig.load(str(tmp_path))
    assert isinstance(cfg, expected_config_type)
    assert cfg.method == expected_method
    assert cfg.format == expected_format
    assert cfg.pack_dtype == expected_pack_dtype


# Per-class factory coercion, written out from the former `if target_cls is X`
# chain: (coerced method, replacement for a foreign format, other kept formats,
# kwargs normalizer and a payload it accepts).
_FACTORY_CONTRACT = {
    "GPTQConfig": (METHOD.GPTQ, None, (), None),
    "ADMMQConfig": (METHOD.ADMMQ, None, (), None),
    "QuantEaseConfig": (METHOD.QUANTEASE, None, (), None),
    "SignRoundConfig": (METHOD.SIGNROUND, None, (), None),
    "TSGOConfig": (METHOD.TSGO, None, (), None),
    "TesseraQConfig": (METHOD.TESSERAQ, None, (), None),
    "VQRoundConfig": (METHOD.VQROUND, None, (), None),
    "QescConfig": (METHOD.QESC, None, (), None),
    "AWQConfig": (METHOD.AWQ, None, (), None),
    "CPTCConfig": (METHOD.CPTC, None, (), None),
    "ParoConfig": (METHOD.PARO, FORMAT.PARO, (), None),
    "QQQConfig": (METHOD.QQQ, FORMAT.QQQ, (), None),
    "VPTQConfig": (METHOD.VPTQ, FORMAT.VPTQ, (), None),
    "TetraConfig": (METHOD.TETRA, FORMAT.TETRA, (), None),
    "AQLMConfig": (METHOD.AQLM, FORMAT.AQLM, (), None),
    "LLVQConfig": (METHOD.LLVQ, FORMAT.LLVQ, (), None),
    "FITQConfig": (METHOD.FITQ, FORMAT.FITQ, (), None),
    "CDQuantConfig": (METHOD.CDQUANT, FORMAT.CDQUANT, (), None),
    "RPTQConfig": (METHOD.RPTQ, FORMAT.RPTQ, (), None),
    "KronQConfig": (METHOD.KRONQ, FORMAT.KRONQ, (), None),
    "ReCastConfig": (METHOD.RECAST, FORMAT.RECAST, (), None),
    "AffineQuantConfig": (METHOD.AFFINEQUANT, FORMAT.AFFINEQUANT, (), None),
    "FlatQuantConfig": (METHOD.FLATQUANT, FORMAT.FLATQUANT, (), None),
    "DuQuantConfig": (METHOD.DUQUANT, FORMAT.DUQUANT, (), None),
    "GPTVQConfig": (METHOD.GPTVQ, FORMAT.GPTVQ, (), None),
    "AAACConfig": (METHOD.AAAC, FORMAT.AAAC, (), None),
    "SpQRConfig": (METHOD.SPQR, FORMAT.SPQR, (), None),
    "OmniQuantConfig": (
        METHOD.OMNIQUANT,
        FORMAT.GPTQ,
        (FORMAT.GPTQ_V2, FORMAT.GPTQ_P, FORMAT.MARLIN, FORMAT.BITBLAS),
        None,
    ),
    "NF12Config": (METHOD.NF12, FORMAT.NF12, (), None),
    "TTBlockfloatConfig": (METHOD.TT_BLOCKFLOAT, FORMAT.TT_BLOCKFLOAT, (), None),
    "EXL3Config": (METHOD.EXL3, FORMAT.EXL3, (), None),
    "MDBFConfig": (METHOD.MDBF, FORMAT.MDBF, (), None),
    "MacaqConfig": (METHOD.MACAQ, FORMAT.MXFP4_MACAQ, (FORMAT.MXFP4,), None),
    "FP8Config": (METHOD.FP8, None, (), ("_normalize_fp8_kwargs", {"format": "e5m2", "weight_block_size": [128, 128]})),
    "BitsAndBytesConfig": (METHOD.BITSANDBYTES, None, (), ("_normalize_bitsandbytes_kwargs", {"bits": 4, "format": "fp4"})),
    "RTNConfig": (METHOD.GPTQ, None, (), ("_normalize_rtn_kwargs", {"bits": 4, "weight_only": {"method": "gguf"}})),
    "GGUFConfig": (METHOD.GGUF, None, (), ("_normalize_gguf_kwargs", {"bits": "q4_k_m"})),
}


@pytest.mark.parametrize("class_name", sorted(_FACTORY_CONTRACT))
def test_factory_payload_coercion_follows_per_class_contract(class_name, monkeypatch):
    target_cls = getattr(config_module, class_name)
    expected_method, forced_format, kept_formats, normalizer = _FACTORY_CONTRACT[class_name]
    foreign = (METHOD.QQQ if expected_method == METHOD.AWQ else METHOD.AWQ).value
    normalize = config_module._normalize_quantize_config_payload_for_target_cls

    if normalizer is not None:
        # The class's own kwargs normalizer runs exactly once, after method coercion.
        name, extra = normalizer
        expected = getattr(config_module, name)({**extra, "method": expected_method})
        expected = config_module._filter_quantize_config_payload_for_target_cls(target_cls, expected)
        assert config_module._prepare_target_quantize_config_kwargs(target_cls, {"method": foreign, **extra}) == expected
        return

    logs = []
    monkeypatch.setattr(config_module.log, "info", lambda msg, *a, **k: logs.append(("info", msg)))
    monkeypatch.setattr(config_module.log, "warn", lambda msg, *a, **k: logs.append(("warn", msg)))
    out = normalize(target_cls, {"method": foreign, "format": "GEMV", "weight_only": "kept"})
    assert out["method"] == expected_method and out["weight_only"] == "kept"
    assert [level for level, msg in logs if f"`{target_cls.__name__}`" in msg] == ["warn"]
    format_fixes = [msg for _, msg in logs if "Auto fix `format`" in msg]
    if forced_format is None:
        assert out["format"] == "GEMV" and not format_fixes
        return
    assert out["format"] == forced_format
    assert format_fixes == [f"QuantizeConfig: Auto fix `format` to `{forced_format}`"]
    for kept in (forced_format,) + kept_formats:
        logs.clear()
        assert normalize(target_cls, {"method": expected_method.value, "format": kept.value.upper()}) == {
            "method": expected_method,
            "format": kept,
        }
        assert not logs
    # An unparseable format is left for the class to reject.
    assert normalize(target_cls, {"format": "not-a-format"})["format"] == "not-a-format"


_GPTQ_FORMATS = (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P, FORMAT.MARLIN, FORMAT.BITBLAS)

# Per-class answers, written out from the former one-line method overrides:
# (allowed method, export formats, `desc_act=None` default, weight-only
# lifecycle, load-only).
_DECLARED_CONTRACT = {
    "GPTQConfig": (METHOD.GPTQ, _GPTQ_FORMATS, False, False, False),
    "ADMMQConfig": (METHOD.ADMMQ, _GPTQ_FORMATS, False, False, False),
    "QuantEaseConfig": (METHOD.QUANTEASE, _GPTQ_FORMATS, False, False, False),
    "SignRoundConfig": (METHOD.SIGNROUND, _GPTQ_FORMATS, False, False, False),
    "TSGOConfig": (METHOD.TSGO, _GPTQ_FORMATS, False, False, False),
    "TesseraQConfig": (
        METHOD.TESSERAQ, (FORMAT.GPTQ, FORMAT.GPTQ_V2), False, False, False,
    ),
    "VQRoundConfig": (METHOD.VQROUND, _GPTQ_FORMATS, False, False, False),
    "OstQuantConfig": (METHOD.OSTQUANT, _GPTQ_FORMATS, False, False, False),
    "OmniQuantConfig": (METHOD.OMNIQUANT, _GPTQ_FORMATS, False, False, False),
    "QescConfig": (METHOD.QESC, _GPTQ_FORMATS, False, False, False),
    "AWQConfig": (
        METHOD.AWQ,
        (FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.MARLIN, FORMAT.BITBLAS, FORMAT.LLM_AWQ),
        False, False, False,
    ),
    "ParoConfig": (METHOD.PARO, (FORMAT.PARO,), True, False, False),
    "QQQConfig": (METHOD.QQQ, (FORMAT.QQQ,), False, False, False),
    "TWLAConfig": (METHOD.TWLA, (FORMAT.TWLA,), False, False, False),
    "VPTQConfig": (METHOD.VPTQ, (FORMAT.VPTQ,), False, False, False),
    "TetraConfig": (METHOD.TETRA, (FORMAT.TETRA,), False, False, False),
    "AQLMConfig": (METHOD.AQLM, (FORMAT.AQLM,), False, False, False),
    "LLVQConfig": (METHOD.LLVQ, (FORMAT.LLVQ,), False, False, False),
    "FITQConfig": (METHOD.FITQ, (FORMAT.FITQ,), False, False, False),
    "CDQuantConfig": (METHOD.CDQUANT, (FORMAT.CDQUANT,), False, False, False),
    "RPTQConfig": (METHOD.RPTQ, (FORMAT.RPTQ,), False, False, False),
    "KronQConfig": (METHOD.KRONQ, (FORMAT.KRONQ,), False, False, False),
    "OWQConfig": (METHOD.OWQ, (FORMAT.OWQ,), False, False, False),
    "MixLLMConfig": (METHOD.MIXLLM, (FORMAT.MIXLLM,), False, False, False),
    "QuikConfig": (METHOD.QUIK, (FORMAT.QUIK,), False, False, False),
    "SqueezeLLMConfig": (METHOD.SQUEEZELLM, (FORMAT.SQUEEZELLM,), False, False, False),
    "ReCastConfig": (METHOD.RECAST, (FORMAT.RECAST,), False, False, False),
    "AffineQuantConfig": (METHOD.AFFINEQUANT, (FORMAT.AFFINEQUANT,), False, False, False),
    "FlatQuantConfig": (METHOD.FLATQUANT, (FORMAT.FLATQUANT,), False, False, False),
    "DuQuantConfig": (METHOD.DUQUANT, (FORMAT.DUQUANT,), False, False, False),
    "GPTVQConfig": (METHOD.GPTVQ, (FORMAT.GPTVQ,), False, False, False),
    "AAACConfig": (METHOD.AAAC, (FORMAT.AAAC,), False, False, False),
    "SpQRConfig": (METHOD.SPQR, (FORMAT.SPQR,), False, False, False),
    "SlimLLMConfig": (METHOD.SLIM_LLM, (FORMAT.SLIM_LLM,), False, False, False),
    "FTQConfig": (METHOD.FTQ, (FORMAT.FTQ,), False, True, False),
    "MDBFConfig": (METHOD.MDBF, (FORMAT.MDBF,), False, True, False),
    "MacaqConfig": (METHOD.MACAQ, (FORMAT.MXFP4_MACAQ, FORMAT.MXFP4), False, False, False),
    "NVFP4Config": (METHOD.NVFP4, (FORMAT.NVFP4,), False, False, False),
    "FP8Config": (METHOD.FP8, (FORMAT.FP8,), False, True, True),
    "CPTCConfig": (METHOD.CPTC, (FORMAT.CPTC,), False, True, False),
    "NF12Config": (METHOD.NF12, (FORMAT.NF12,), False, True, False),
    "TTBlockfloatConfig": (METHOD.TT_BLOCKFLOAT, (FORMAT.TT_BLOCKFLOAT,), False, True, False),
    "BitsAndBytesConfig": (METHOD.BITSANDBYTES, (FORMAT.BITSANDBYTES,), False, True, False),
    "EXL3Config": (METHOD.EXL3, (FORMAT.EXL3,), False, False, False),
    "RTNConfig": (
        METHOD.GPTQ,
        (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P, FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ),
        False, True, False,
    ),
    "SINQConfig": (METHOD.SINQ, (FORMAT.SINQ,), False, True, False),
    "GGUFConfig": (METHOD.GGUF, (FORMAT.GGUF,), False, True, False),
}


def test_declared_contract_covers_every_concrete_class():
    assert sorted(_DECLARED_CONTRACT) == sorted(cls.__name__ for cls in config_module._CONCRETE_QUANTIZE_CONFIG_CLASSES)


@pytest.mark.parametrize("class_name", sorted(_DECLARED_CONTRACT))
def test_declared_method_formats_and_lifecycle_match_per_class_contract(class_name):
    method, formats, desc_act_default, weight_only, load_only = _DECLARED_CONTRACT[class_name]
    cls = getattr(config_module, class_name)
    kwargs = {"qesc_top_k": 4} if class_name == "QescConfig" else {}
    cfg = cls(**kwargs)

    assert cfg.allowed_quant_methods() == (method,)
    assert cfg.supported_export_formats() == formats
    assert cfg.default_desc_act() is desc_act_default
    assert cfg.uses_weight_only_lifecycle() is weight_only
    assert cfg.requires_calibration_dataset() is (not weight_only)
    assert cfg.is_load_only() is load_only
    if class_name != "GGUFConfig":  # GGUF `desc_act` is `init=False`
        assert cls(desc_act=None, **kwargs).desc_act is desc_act_default


def test_third_party_subclass_method_overrides_still_decide():
    from dataclasses import dataclass

    def subclass(parent, **methods):
        return dataclass(type(f"User{parent.__name__}", (parent,), {"__module__": __name__, **methods}))

    paro = config_module.ParoConfig
    assert paro(desc_act=None).desc_act is True
    assert subclass(paro, default_desc_act=lambda self: False)(desc_act=None).desc_act is False
    with pytest.raises(ValueError, match=r"`method` must be one of \['awq'\]"):
        subclass(GPTQConfig, allowed_quant_methods=lambda self: (METHOD.AWQ,))()
    narrowed = subclass(AWQConfig, supported_export_formats=lambda self: (FORMAT.GEMM,))
    with pytest.raises(ValueError, match="unsupported export"):
        narrowed(format=FORMAT.GEMV)
    assert AWQConfig(format=FORMAT.GEMV).format == FORMAT.GEMV
    calibrated_rtn = subclass(RTNConfig, uses_weight_only_lifecycle=lambda self: False)()
    assert calibrated_rtn.requires_calibration_dataset() is True
    assert subclass(GPTQConfig, is_load_only=lambda self: True)().is_load_only() is True


def test_factory_payload_coercion_gguf_gptq_and_macaq_rotation(monkeypatch):
    warnings = []
    monkeypatch.setattr(config_module.log, "warn", lambda msg, *a, **k: warnings.append(msg))
    normalize = config_module._normalize_quantize_config_payload_for_target_cls
    assert normalize(GGUFConfig, {"method": "gptq", "bits": 4})["method"] == METHOD.GGUF
    assert not warnings
    payload = {"method": "macaq", "macaq_rotation": "hadamard", "rotation": None}
    macaq = normalize(config_module.MacaqConfig, payload)
    assert macaq["rotation"] == "hadamard" and "macaq_rotation" not in macaq
    assert normalize(GPTQConfig, payload)["macaq_rotation"] == "hadamard"


# `method == M or format == F` order of the former if-chain, after the GGUF,
# weight-only, FP8 and bitsandbytes probes. None: no such trigger.
_RESOLUTION_ORDER = (
    ("exl3", "exl3", "EXL3Config"),
    ("paro", "paro", "ParoConfig"),
    ("vptq", "vptq", "VPTQConfig"),
    ("tetra", "tetra", "TetraConfig"),
    ("llvq", "llvq", "LLVQConfig"),
    ("fitq", "fitq", "FITQConfig"),
    ("cdquant", "cdquant", "CDQuantConfig"),
    ("rptq", "rptq", "RPTQConfig"),
    ("kronq", "kronq", "KronQConfig"),
    ("recast", "recast", "ReCastConfig"),
    ("affinequant", "affinequant", "AffineQuantConfig"),
    ("flatquant", "flatquant", "FlatQuantConfig"),
    ("duquant", "duquant", "DuQuantConfig"),
    ("gptvq", "gptvq", "GPTVQConfig"),
    ("aaac", "aaac", "AAACConfig"),
    ("spqr", "spqr", "SpQRConfig"),
    ("mdbf", "mdbf_v1", "MDBFConfig"),
    (None, "mxfp4_macaq", "MacaqConfig"),
    ("nf12", "nf12", "NF12Config"),
    ("cptc", "cptc", "CPTCConfig"),
    ("tt-blockfloat", "tt_blockfloat", "TTBlockfloatConfig"),
    ("qqq", "qqq", "QQQConfig"),
    ("admmq", None, "ADMMQConfig"),
    ("quantease", None, "QuantEaseConfig"),
    ("signround", None, "SignRoundConfig"),
    ("tsgo", None, "TSGOConfig"),
    ("omniquant", None, "OmniQuantConfig"),
    ("qesc", None, "QescConfig"),
    ("tesseraq", None, "TesseraQConfig"),
    ("vqround", None, "VQRoundConfig"),
    ("awq", None, "AWQConfig"),
)
# Every earlier row's format paired with every later row's method.
_RESOLUTION_CASES = [
    ({"method": later_method, "format": earlier_format}, earlier_name)
    for index, (_, earlier_format, earlier_name) in enumerate(_RESOLUTION_ORDER)
    for later_method, _, _ in _RESOLUTION_ORDER[index + 1:]
    if earlier_format is not None and later_method is not None
]


@pytest.mark.parametrize(
    "payload,expected_name",
    _RESOLUTION_CASES
    + [
        ({"method": "admmq", "format": "gemm"}, "ADMMQConfig"),
        ({"method": "quantease", "format": "gemm"}, "QuantEaseConfig"),
        ({"method": "quantease", "format": "gptq"}, "QuantEaseConfig"),
        ({"method": "signround", "format": "gptq"}, "SignRoundConfig"),
        ({"method": "tsgo", "format": "gemm"}, "TSGOConfig"),
        ({"method": "qesc", "format": "gptq"}, "QescConfig"),
        ({"method": "tesseraq", "format": "gemm"}, "TesseraQConfig"),
        ({"method": "vqround", "format": "gemm"}, "VQRoundConfig"),
        ({"method": "awq", "format": "gptq"}, "AWQConfig"),
        ({"method": "gptq", "format": "gemv"}, "AWQConfig"),
        ({"method": "macaq", "format": "exl3"}, "MacaqConfig"),
        ({"method": "exl3", "format": "fp8"}, "FP8Config"),
        ({"method": "paro", "format": "bitsandbytes"}, "BitsAndBytesConfig"),
        ({"method": "gptq", "format": "marlin"}, "GPTQConfig"),
        ({"method": "awq", "format": "marlin"}, "AWQConfig"),
        ({"method": "bogus", "format": "bogus"}, "GPTQConfig"),
    ],
)
def test_quantize_config_class_resolution_order(payload, expected_name):
    assert config_module._resolve_quantize_config_class(payload).__name__ == expected_name


# Non-default constructor kwargs so a reload that drops a class's own
# normalization (MACaQ `macaq_rotation`, GGUF/BnB/FP8 formats) is visible.
_SUBCLASS_CONSTRUCTOR_KWARGS = {
    "QescConfig": {"qesc_top_k": 4},
    "AWQConfig": {"format": FORMAT.GEMV, "sym": False},
    "MacaqConfig": {"rotation": "none"},
    "KronQConfig": {"rotation": "none", "seed": 3},
    "RPTQConfig": {
        "activation_bits": 8,
        "activation_dynamic": False,
        "clusters": 4,
    },
    "FP8Config": {"format": "float8_e5m2"},
    "BitsAndBytesConfig": {"format": "nf4"},
    "GGUFConfig": {"bits": "q4_k_m"},
    "AAACConfig": {"group_size": 16, "selection_group_size": 4, "outer_iters": 2, "inner_iters": 3},
    "SpQRConfig": {
        "outlier_relative_threshold": 0.5,
        "simplified_outliers": True,
    },
}

# Legacy payloads without `sym` that go through each class's
# `_FACTORY_KWARGS_NORMALIZER` or its own method/format coercion.
_SUBCLASS_LEGACY_PAYLOADS = {
    "AWQConfig": {"bits": 4, "zero_point": True, "version": "gemm"},
    "MacaqConfig": {"method": "macaq", "macaq_rotation": "none"},
    "KronQConfig": {"method": "kronq", "kronq_rotation": "none", "rotation": None},
    "FP8Config": {"method": "fp8", "fmt": "e5m2"},
    "BitsAndBytesConfig": {"method": "bitsandbytes", "bnb_quant_type": "nf4"},
    "GGUFConfig": {"method": "gptq", "bits": 4, "format": "q_k_m"},
}


def _third_party_subclass(parent):
    from dataclasses import dataclass

    return dataclass(type(f"User{parent.__name__}", (parent,), {"__module__": __name__}))


def _capture_warnings(monkeypatch, cls_name):
    messages = []
    monkeypatch.setattr(
        config_module.log, "warn", lambda msg, *a, **k: messages.append(str(msg).replace(f"`{cls_name}`", "`<CLS>`"))
    )
    return messages


@pytest.mark.parametrize("parent", config_module._CONCRETE_QUANTIZE_CONFIG_CLASSES, ids=lambda cls: cls.__name__)
def test_third_party_subclass_round_trips_like_its_parent(parent, tmp_path, monkeypatch):
    sub = _third_party_subclass(parent)
    kwargs = _SUBCLASS_CONSTRUCTOR_KWARGS.get(parent.__name__, {})
    original = sub(**kwargs)
    # The parent built directly, never through a loader, is the oracle.
    expected = parent(**kwargs).to_dict()
    assert original.to_dict() == expected

    payload = json.loads(json.dumps(original.to_dict(), indent=2))
    original.save(str(tmp_path))
    parent_warnings = _capture_warnings(monkeypatch, parent.__name__)
    parent.load(str(tmp_path))
    sub_warnings = _capture_warnings(monkeypatch, sub.__name__)
    loaded = [sub.from_quant_config(payload), sub.load(str(tmp_path))]

    for cfg in loaded:
        assert type(cfg) is sub
        assert cfg.method == original.method
        assert cfg.format == original.format
        assert cfg.to_dict() == expected
    assert not [msg for msg in sub_warnings if "incompatible" in msg]
    assert sub_warnings == parent_warnings + parent_warnings


@pytest.mark.parametrize("class_name", sorted(_SUBCLASS_LEGACY_PAYLOADS))
def test_third_party_subclass_loads_legacy_payload_like_its_parent(class_name, monkeypatch):
    parent = getattr(config_module, class_name)
    sub = _third_party_subclass(parent)
    payload = _SUBCLASS_LEGACY_PAYLOADS[class_name]

    parent_warnings = _capture_warnings(monkeypatch, parent.__name__)
    expected = parent.from_quant_config(json.loads(json.dumps(payload)))
    sub_warnings = _capture_warnings(monkeypatch, sub.__name__)
    cfg = sub.from_quant_config(json.loads(json.dumps(payload)))

    assert type(expected) is parent and type(cfg) is sub
    assert cfg.to_dict() == expected.to_dict()
    assert sub_warnings == parent_warnings


def test_every_concrete_quantizer_config_is_public():
    import gptqmodel
    from gptqmodel.quantization.config import _CONCRETE_QUANTIZE_CONFIG_CLASSES

    for config_cls in _CONCRETE_QUANTIZE_CONFIG_CLASSES:
        assert getattr(gptqmodel, config_cls.__name__) is config_cls
