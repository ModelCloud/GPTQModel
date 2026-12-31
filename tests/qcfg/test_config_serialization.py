# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Config serialization must survive construction, reload, and re-save.

Issue #4052: ``EXL3Config`` bypassed the base ``__post_init__`` normalisation,
so ``auto_dtype_cast``, ``telemetry``, and ``mse`` stayed raw strings/dicts and
``to_dict`` crashed. The same audit found ``static_groups`` written to
``meta`` but never read back, and bool fields coerced with ``bool()``.
"""

import pytest
import torch

from gptqmodel.quantization.config import (
    FORMAT,
    AAACConfig,
    ADMMQConfig,
    AffineQuantConfig,
    AutoDtypeCast,
    AutoModuleDecoderConfig,
    AWQConfig,
    BitsAndBytesConfig,
    CDQuantConfig,
    DuQuantConfig,
    EXL3Config,
    FlatQuantConfig,
    FP8Config,
    GGUFConfig,
    GPTQConfig,
    GPTVQConfig,
    KronQConfig,
    MacaqConfig,
    MSEConfig,
    NF12Config,
    ParoConfig,
    QescConfig,
    QQQConfig,
    QuantEaseConfig,
    QuantizeConfig,
    ReCastConfig,
    RPTQConfig,
    RTNConfig,
    SpQRConfig,
    TelemetryConfig,
    TesseraQConfig,
    TSGOConfig,
    TTBlockfloatConfig,
    VPTQConfig,
    VQRoundConfig,
)


CONFIG_CLASSES = (
    GPTQConfig,
    TSGOConfig,
    AWQConfig,
    ParoConfig,
    QQQConfig,
    QuantEaseConfig,
    VPTQConfig,
    NF12Config,
    TTBlockfloatConfig,
    FP8Config,
    BitsAndBytesConfig,
    EXL3Config,
    RTNConfig,
    GGUFConfig,
    CDQuantConfig,
    KronQConfig,
    ReCastConfig,
    AffineQuantConfig,
    FlatQuantConfig,
    DuQuantConfig,
    RPTQConfig,
    GPTVQConfig,
    AAACConfig,
    SpQRConfig,
    VQRoundConfig,
    QescConfig,
    TesseraQConfig,
)


#: Methods whose quantizer reads the MSE shrink grid. Every other config
#: refuses a non-default ``mse`` at construction (#5583), so the sweep
#: exercises the dict-to-dataclass normalization with the default value there.
MSE_APPLIED = (GPTQConfig, QQQConfig, QescConfig, QuantEaseConfig, VQRoundConfig, RTNConfig)


def _config_kwargs(config_cls, **kwargs):
    if config_cls is QescConfig:
        kwargs.setdefault("qesc_top_k", 4)
    return kwargs


@pytest.mark.parametrize("config_cls", CONFIG_CLASSES, ids=lambda cls: cls.__name__)
def test_every_concrete_config_normalizes_serialized_fields(config_cls):
    mse = 2.4 if config_cls in MSE_APPLIED else {"norm": 0.0}
    config = config_cls(**_config_kwargs(
        config_cls,
        auto_dtype_cast="off",
        telemetry={"device": True},
        mse=mse,
    ))

    assert config.auto_dtype_cast is AutoDtypeCast.OFF
    assert isinstance(config.telemetry, TelemetryConfig)
    assert config.telemetry.device is True
    assert isinstance(config.mse, MSEConfig)
    assert config.mse.norm == (2.4 if config_cls in MSE_APPLIED else 0.0)


def test_exl3_config_round_trips_serialized_fields():
    # EXL3 refuses a non-default `mse` at construction (#5583); this still
    # pins that a dict payload is normalized into the dataclass, which the
    # #4052 bypass broke.
    config = EXL3Config(
        bits=3,
        auto_dtype_cast="off",
        telemetry=TelemetryConfig(device=True),
        mse={"norm": 0.0},
    )

    payload = config.to_dict()
    assert payload["auto_dtype_cast"] == "off"
    assert payload["meta"]["telemetry"] == {"device": True}

    reloaded = EXL3Config.from_quant_config(payload)
    assert reloaded.auto_dtype_cast is AutoDtypeCast.OFF
    assert isinstance(reloaded.telemetry, TelemetryConfig)
    assert isinstance(reloaded.mse, MSEConfig)
    assert reloaded.to_dict() == payload


def test_spqr_config_round_trips_method_specific_fields():
    config = SpQRConfig(
        outlier_relative_threshold=0.5,
        simplified_outliers=True,
    )

    payload = config.to_dict()
    assert payload["row_group_size"] == 16
    assert payload["outlier_relative_threshold"] == 0.5
    assert payload["simplified_outliers"] is True
    assert payload["layout_version"] == "spqr-v1"

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SpQRConfig)
    assert reloaded.to_dict() == payload


@pytest.mark.parametrize(
    ("format_value", "expected_quant_method"),
    [
        (FORMAT.GPTQ, "gptq"),
        (FORMAT.GPTQ_V2, "gptq"),
        (FORMAT.GEMM, "awq"),
        (FORMAT.GEMV, "awq"),
        (FORMAT.GEMV_FAST, "awq"),
        (FORMAT.LLM_AWQ, "awq"),
    ],
)
def test_rtn_config_serializes_export_quant_method(format_value, expected_quant_method):
    """RTN's AWQ export formats must not be labelled `quant_method: gptq`."""

    from transformers.quantizers import AutoQuantizationConfig

    config = RTNConfig(bits=4, group_size=128, format=format_value)
    payload = config.to_dict()

    assert payload["method"] == "gptq"
    assert payload["quant_method"] == expected_quant_method

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, RTNConfig)
    assert reloaded.export_quant_method().value == expected_quant_method
    # transformers must route the serialized payload to the matching loader.
    assert type(AutoQuantizationConfig.from_dict(payload)).__name__ == (
        "AwqConfig" if expected_quant_method == "awq" else "GPTQConfig"
    )


def test_exl3_config_rejects_invalid_auto_dtype_cast():
    with pytest.raises(ValueError, match="auto_dtype_cast"):
        EXL3Config(auto_dtype_cast="bogus")


def test_static_groups_written_to_meta_reloads():
    config = GPTQConfig(bits=4, static_groups=True)
    # The writer records this field in `meta`, not as a top-level config key.
    config.meta_set("static_groups", True)

    payload = config.to_dict()
    assert payload["meta"]["static_groups"] is True

    reloaded = GPTQConfig.from_quant_config(payload)
    assert reloaded.static_groups is True
    assert GPTQConfig.from_quant_config(GPTQConfig(bits=4).to_dict()).static_groups is False


@pytest.mark.parametrize("config_cls", CONFIG_CLASSES, ids=lambda cls: cls.__name__)
def test_true_sequential_round_trips_for_every_concrete_config(config_cls):
    """#4382: the shared serializer must not drop `true_sequential`."""

    config = config_cls(**_config_kwargs(config_cls, true_sequential=False))

    payload = config.to_dict()

    assert payload["meta"]["true_sequential"] is False
    assert QuantizeConfig(**payload).true_sequential is False
    assert QuantizeConfig.from_quant_config(payload).true_sequential is False


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("desc_act", "False"),
        ("desc_act", 1),
        ("sym", "False"),
        ("sym", 1),
    ),
)
def test_bool_fields_reject_non_bool_values(field_name, value):
    with pytest.raises(TypeError, match=field_name):
        GPTQConfig(**{field_name: value})


def test_bool_fields_still_accept_bools():
    config = GPTQConfig(desc_act=False, sym=False)
    assert config.desc_act is False
    assert config.sym is False


# `quantize_config.json` is `json.dumps(to_dict(), indent=2)` without
# `sort_keys`, so key order is checkpoint format. Expected keys are the literal
# order the per-class writers produced before `_OUTPUT_FIELDS`, `_META_FIELDS`
# and `_STRIP_META_KEYS` replaced them.
_PARO_META_TAIL = (
    "opt_rotation_epochs opt_finetune_epochs opt_train_samples opt_validation_samples opt_batch_size opt_rotation_lr "
    "opt_weight_lr opt_quantizer_lr opt_pair_ratio opt_seed opt_optimizer opt_weight_decay opt_betas opt_eps "
    "opt_amsgrad opt_sgd_momentum opt_sgd_dampening opt_sgd_nesterov opt_fused_rotation opt_gradient_checkpointing "
    "opt_stage_cudagraph opt_amp opt_best_state_dtype opt_train_on_noisy_inputs opt_scope opt_stage_impl "
    "opt_pair_impl opt_quantizer_impl opt_channel_scale_clamp_min opt_channel_scale_clamp_max"
).split()
_ADMMQ_META_TAIL = (
    "max_iter rho rho_update update_iter switch_iter early_stop_tol adaptive_penalty stagnation_window stagnation_tol "
    "refresh_on_stagnation refresh_accept_rel pairswap_mode pairswap_rounds pairswap_pairs pairswap_batch "
    "pairswap_seed pairswap_condition_threshold grid_search"
).split()
_QUANTEASE_META_TAIL = "rounds relax_projection fixed_point_stop".split()
_VQROUND_META_TAIL = (
    "vector_dim codebook_size kmeans_iters initialization rounding_gamma rounding_zeta"
).split()


@pytest.mark.parametrize(
    ("cls", "kwargs", "tail"),
    (
        (GPTQConfig, {"gsq": {"enabled": True}}, "sym gsq"),
        (QQQConfig, {}, "sym wbits"),
        (AWQConfig, {"modules_to_not_convert": ["down_proj"]}, "zero_point sym version modules_to_not_convert"),
        (ParoConfig, {}, "zero_point sym krot"),
        (
            VPTQConfig,
            {},
            "sym vector_lens num_centroids num_res_centroids npercent group_num kmeans_mode kmeans_iters kmeans_tol "
            "kmeans_seed enable_norm norm_dim enable_perm block_size percdamp",
        ),
        (
            MacaqConfig,
            {},
            "sym block_size had_block do_flip n_flip_iters fast_flip compile_flip ridge pre_mode pre_alpha exp_screen "
            "exp_offsets rounding activation_precision macaq_rotation",
        ),
        (
            FP8Config,
            {"weight_scale_method": "block", "weight_block_size": [128, 128]},
            "weight_scale_method weight_block_size weight_scale_semantics",
        ),
        (BitsAndBytesConfig, {}, "block_size compress_statistics"),
        (EXL3Config, {"head_bits": 6}, "head_bits out_scales codebook"),
        (RTNConfig, {}, "sym"),
        (
            SpQRConfig,
            {},
            "row_group_size outlier_relative_threshold simplified_outliers layout_version sym",
        ),
        (
            DuQuantConfig,
            {},
            "activation_bits block_size max_rotation_steps permutation_rounds alpha "
            "clip_ratio_activation clip_ratio_weight rotation_seed shared_rotation "
            "smoothing layout_version sym",
        ),
    ),
)
def test_to_dict_declared_top_level_key_order(cls, kwargs, tail):
    keys = list(cls(**kwargs).to_dict())
    assert keys[keys.index("meta") + 1:] == tail.split()


def test_to_dict_declared_meta_fields_follow_method_meta():
    paro = ParoConfig(preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)])
    assert list(paro.to_dict()["meta"])[-31:] == ["preprocessors"] + _PARO_META_TAIL
    admmq_tail = ["hessian", *_ADMMQ_META_TAIL]
    assert list(ADMMQConfig().to_dict()["meta"])[-len(admmq_tail):] == admmq_tail
    quantease_tail = ["hessian", *_QUANTEASE_META_TAIL]
    assert list(QuantEaseConfig().to_dict()["meta"])[-len(quantease_tail):] == quantease_tail
    vqround_tail = ["hessian", *_VQROUND_META_TAIL]
    assert list(VQRoundConfig().to_dict()["meta"])[-len(vqround_tail):] == vqround_tail


def test_admmq_grid_search_round_trips():
    payload = ADMMQConfig(grid_search="always").to_dict()
    assert payload["meta"]["grid_search"] == "always"

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, ADMMQConfig)
    assert reloaded.grid_search == "always"
    assert reloaded.to_dict() == payload


def test_to_dict_declared_list_fields_are_fresh_lists():
    vptq = VPTQConfig(vector_lens=(-1, 4))
    out = vptq.to_dict()
    assert out["vector_lens"] == [-1, 4] and out["num_centroids"] is not vptq.num_centroids
    assert ParoConfig(opt_betas=(0.5, 0.6)).to_dict()["meta"]["opt_betas"] == [0.5, 0.6]
    assert MacaqConfig().to_dict()["exp_offsets"] == [1, 0, -1]
    exl3 = EXL3Config(bits=2.5, codebook="mul1").to_dict()
    assert list(exl3)[0] == "bits" and exl3["bits"] == 2.5


@pytest.mark.parametrize(
    ("cls", "kwargs", "meta_keys"),
    (
        (EXL3Config, {}, "quantizer fallback telemetry p2p true_sequential"),
        (GGUFConfig, {"bits": "q4_k_m"}, "quantizer telemetry p2p true_sequential"),
    ),
)
def test_to_dict_strips_execution_only_meta(cls, kwargs, meta_keys):
    meta = {"quantizer": ["q:1"], "offload_to_disk_path": "/x", "pack_impl": "cpu", "weight_only": {"k": 1}}
    assert list(cls(meta=meta, **kwargs).to_dict()["meta"]) == meta_keys.split()
