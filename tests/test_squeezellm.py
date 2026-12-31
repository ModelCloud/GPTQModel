# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SqueezeLLM config, codec, quantizer, kernel and processor contracts."""

import pytest
import torch

from gptqmodel import QuantizeConfig
from gptqmodel.looper.squeezellm_processor import SqueezeLLMProcessor
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import squeezellm_tensor_rules
from gptqmodel.nn_modules.qlinear.squeezellm import SqueezeLLMLinear
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    SqueezeLLMConfig,
)
from gptqmodel.quantization.squeezellm import (
    SqueezeLLMConfigError,
    fit_squeezellm_weight,
    select_squeezellm_outliers,
)
from gptqmodel.quantization.squeezellm_codec import (
    SQUEEZELLM_LAYOUT_VERSION,
    decode_weight,
    stored_bpw,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def test_config_defaults_and_validation():
    config = SqueezeLLMConfig()
    assert config.method is METHOD.SQUEEZELLM
    assert config.format is FORMAT.SQUEEZELLM
    assert config.bits == 4
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is False
    assert config.sensitivity_percent == pytest.approx(0.05)
    assert config.outlier_mode == "percent"
    assert config.outlier_percent == pytest.approx(0.4)
    assert config.outlier_iqr_range == pytest.approx(1.5)
    assert config.max_iters == 50
    assert config.layout_version == SQUEEZELLM_LAYOUT_VERSION == "squeezellm-v1"

    assert SqueezeLLMConfig(bits=3).bits == 3
    assert SqueezeLLMConfig(outlier_mode="iqr", outlier_iqr_range=2.0).outlier_iqr_range == 2.0
    for bad in (1, 2, 5, 3.0, True):
        with pytest.raises(ValueError):
            SqueezeLLMConfig(bits=bad)
    for kwargs in (
        {"group_size": 128},
        {"group_size": 0},
        {"desc_act": True},
        {"sym": True},
        {"outlier_mode": "median"},
        {"sensitivity_percent": -0.1},
        {"outlier_percent": 101.0},
        {"outlier_percent": float("nan")},
        {"outlier_iqr_range": -1.0},
        {"max_iters": 0},
        {"max_iters": True},
        {"layout_version": "squeezellm-v0"},
    ):
        with pytest.raises(ValueError):
            SqueezeLLMConfig(**kwargs)


def test_config_serialization_and_factory_dispatch():
    config = SqueezeLLMConfig(
        bits=3,
        sensitivity_percent=0.1,
        outlier_mode="iqr",
        outlier_percent=0.2,
        outlier_iqr_range=2.5,
        max_iters=17,
    )
    payload = config.to_dict()
    assert payload["method"] == "squeezellm"
    assert payload["format"] == "squeezellm"
    assert payload["quant_method"] == "squeezellm"
    assert payload["layout_version"] == "squeezellm-v1"
    assert payload["sensitivity_percent"] == pytest.approx(0.1)
    assert payload["outlier_mode"] == "iqr"
    assert payload["outlier_percent"] == pytest.approx(0.2)
    assert payload["outlier_iqr_range"] == pytest.approx(2.5)
    assert payload["max_iters"] == 17
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SqueezeLLMConfig)
    assert reloaded.to_dict() == payload

    direct = QuantizeConfig(method="squeezellm", bits=4, group_size=-1)
    assert isinstance(direct, SqueezeLLMConfig)
    assert direct.bits == 4
    with pytest.raises(ValueError):
        QuantizeConfig(method="squeezellm", bits=4, sym=True)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1024, 1024), ("256M", 256 * 1024**2), ("1G", 1024**3)],
)
def test_config_fisher_accumulator_budget_normalization(value, expected):
    config = SqueezeLLMConfig(fisher_accumulator_bytes=value)
    assert config.fisher_accumulator_bytes == expected


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "bad"])
def test_config_fisher_accumulator_budget_validation(value):
    with pytest.raises(ValueError):
        SqueezeLLMConfig(fisher_accumulator_bytes=value)


def test_dynamic_overrides_only_bits():
    config = SqueezeLLMConfig(bits=4, dynamic={r"+:.*down.*": {"bits": 3}})
    assert config.dynamic[r"+:.*down.*"]["bits"] == 3
    with pytest.raises((ValueError, TypeError)):
        SqueezeLLMConfig(dynamic={r"+:.*down.*": {"group_size": 64}})
    with pytest.raises((ValueError, TypeError)):
        SqueezeLLMConfig(dynamic={r"+:.*down.*": {"bits": 2}})


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.SQUEEZELLM,
        quant_method=METHOD.SQUEEZELLM,
        pack=True,
    )
    assert kernel is SqueezeLLMLinear
    assert SqueezeLLMLinear.CONSTRAINTS.methods == (METHOD.SQUEEZELLM,)
    assert SqueezeLLMLinear.CONSTRAINTS.bits == (3, 4)
    assert SqueezeLLMLinear.CONSTRAINTS.sym == (False,)
    assert SqueezeLLMLinear.CONSTRAINTS.desc_act == (False,)
    assert SqueezeLLMLinear.CONSTRAINTS.backends == (BACKEND.SQUEEZELLM_TORCH,)
    assert SqueezeLLMLinear.CONSTRAINTS.devices == (DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM)
    assert BACKEND.SQUEEZELLM_TORCH.value == "squeezellm_torch"
    assert any(cls is SqueezeLLMLinear for cls in iter_quant_linear_kernels())
    SqueezeLLMLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = SqueezeLLMLinear.validate(
        bits=4, group_size=-1, desc_act=False, sym=False,
        in_features=16, out_features=8,
        pack_dtype=torch.int32, dtype=torch.float32,
    )
    assert ok and err is None
    for kwargs in (
        {"bits": 2},
        {"bits": 5},
        {"group_size": 128},
        {"group_size": 0},
        {"desc_act": True},
        {"sym": True},
        {"in_features": 0},
        {"out_features": -1},
    ):
        args = {
            "bits": 4,
            "group_size": -1,
            "desc_act": False,
            "sym": False,
            "in_features": 16,
            "out_features": 8,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
        }
        args.update(kwargs)
        ok, err = SqueezeLLMLinear.validate(**args)
        assert not ok and err is not None, kwargs


def test_processor_plan_registration():
    config = SqueezeLLMConfig(bits=4, group_size=-1)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.SQUEEZELLM,
        pack_backend=BACKEND.SQUEEZELLM_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.SQUEEZELLM
    assert plan.format is FORMAT.SQUEEZELLM
    assert plan.processors == (ProcessorStep.SQUEEZELLM,)
    assert plan.checkpoint_supported is False
    assert processor_class(ProcessorStep.SQUEEZELLM) is SqueezeLLMProcessor
    assert SqueezeLLMProcessor.method is METHOD.SQUEEZELLM
    assert SqueezeLLMProcessor.format is FORMAT.SQUEEZELLM


def test_checkpoint_tensor_rules_and_linear_buffers():
    module = SqueezeLLMLinear(
        bits=4, in_features=33, out_features=4, bias=True,
        backend=BACKEND.SQUEEZELLM_TORCH, format=FORMAT.SQUEEZELLM,
    )
    assert module.squeezellm_qweight.shape == (8, 4)
    assert module.squeezellm_qweight.dtype == torch.int32
    assert module.squeezellm_codebook.shape == (4, 16)
    assert module.squeezellm_codebook.dtype == torch.float32
    assert module.squeezellm_rows.shape == (5,)
    assert module.squeezellm_cols.dtype == torch.int32
    assert module.squeezellm_vals.dtype == torch.float32
    assert module.bias.dtype == torch.float32
    assert "weight" not in module.state_dict()
    assert set(module.VARIABLE_SHAPE_BUFFERS) == {
        "squeezellm_cols", "squeezellm_vals"
    }

    rules = squeezellm_tensor_rules({
        "in_features": 33, "out_features": 4, "bits": 4, "bias": True,
    })
    assert set(rules) == {
        "squeezellm_qweight", "squeezellm_codebook", "squeezellm_rows",
        "squeezellm_cols", "squeezellm_vals", "bias",
    }
    assert rules["squeezellm_qweight"].accepts((8, 4), torch.int32)
    assert rules["squeezellm_cols"].accepts((132,), torch.int32)
    assert rules["squeezellm_vals"].accepts((132,), torch.float32)
    assert rules["bias"].accepts((4,), torch.float32)
    assert not rules["squeezellm_cols"].accepts((133,), torch.int32)


def test_outlier_selection_percent_is_deterministic_with_ties():
    weight = torch.arange(10, dtype=torch.float32).reshape(1, 10) + 1.0
    fisher = torch.ones((1, 10), dtype=torch.float32)
    mask, stats = select_squeezellm_outliers(
        weight, fisher,
        sensitivity_percent=20.0,
        outlier_mode="percent",
        outlier_percent=20.0,
        outlier_iqr_range=1.5,
    )
    # Ties resolve to the lowest positions: sensitivity picks columns 0 and 1.
    assert mask[0, :2].all()
    # Magnitude selects the two largest remaining weights (columns 8 and 9).
    assert mask[0, 8:10].all()
    assert not mask[0, 2:8].any()
    assert stats == {"sensitivity_count": 2, "magnitude_count": 2, "outlier_count": 4}


def test_outlier_selection_iqr_threshold():
    weight = torch.tensor(
        [[-1.0, -1.0, -1.0, -1.0, -0.5, -0.5, 0.0, 0.0, 0.0, 10.0]]
    )
    fisher = torch.zeros_like(weight)
    mask, stats = select_squeezellm_outliers(
        weight, fisher,
        sensitivity_percent=0.0,
        outlier_mode="iqr",
        outlier_percent=0.4,
        outlier_iqr_range=1.5,
    )
    assert mask[0, 9] and not mask[0, :9].any()
    assert stats["outlier_count"] == 1


def test_fit_keeps_natural_zeros_with_positive_fisher():
    weight = torch.tensor([[0.0, 5.0, 0.0, 5.0]])
    fisher = torch.ones_like(weight)
    with pytest.raises(ValueError):
        fit_squeezellm_weight(weight, fisher, bits=1)

    result = fit_squeezellm_weight(
        weight, fisher, bits=3,
        sensitivity_percent=0.0, outlier_percent=0.0, max_iters=10,
    )
    decoded = decode_weight(
        result.qweight, result.codebook, result.rows, result.cols,
        result.vals, result.out_features, result.in_features, result.bits,
    )
    torch.testing.assert_close(decoded, weight, rtol=0, atol=1e-6)
    assert result.stats["mse"] == pytest.approx(0.0, abs=1e-12)


def test_fit_zero_fisher_row_uses_uniform_retained_weights():
    weight = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    fisher = torch.zeros_like(weight)
    result = fit_squeezellm_weight(
        weight, fisher, bits=3,
        sensitivity_percent=0.0, outlier_percent=0.0, max_iters=10,
    )
    assert set(result.codebook[0].tolist()) == {0.0, 10.0}
    decoded = decode_weight(
        result.qweight, result.codebook, result.rows, result.cols,
        result.vals, result.out_features, result.in_features, result.bits,
    )
    torch.testing.assert_close(decoded, weight, rtol=0, atol=1e-6)


def test_fit_outliers_become_sparse_residuals_and_roundtrip():
    torch.manual_seed(4)
    weight = torch.randn(4, 24)
    weight[0, 3] = 30.0
    weight[2, 9] = -25.0
    fisher = torch.rand_like(weight) + 0.5
    result = fit_squeezellm_weight(
        weight, fisher, bits=4,
        sensitivity_percent=0.0, outlier_percent=5.0, max_iters=10,
    )
    assert result.nnz > 0
    assert result.rows[0].item() == 0
    assert result.rows[-1].item() == result.nnz
    assert result.cols.dtype == torch.int32
    assert result.vals.dtype == torch.float32
    decoded = decode_weight(
        result.qweight, result.codebook, result.rows, result.cols,
        result.vals, result.out_features, result.in_features, result.bits,
    )
    torch.testing.assert_close(decoded, result.quantized_weight, rtol=0, atol=0)
    zero_index = result.codebook.abs().argmin(dim=1)
    counts = (result.rows[1:] - result.rows[:-1]).tolist()
    row_ids = torch.repeat_interleave(
        torch.arange(result.out_features), torch.tensor(counts)
    ).tolist()
    for row, col, residual in zip(
        row_ids, result.cols.tolist(), result.vals.tolist()
    ):
        expected = weight[row, col] - result.codebook[row, zero_index[row]]
        assert residual == pytest.approx(expected.item(), abs=1e-6)
        assert decoded[row, col].item() == pytest.approx(
            weight[row, col].item(), abs=2e-6
        )


def test_fit_is_deterministic_and_reports_stored_bpw():
    torch.manual_seed(11)
    weight = torch.randn(6, 40)
    fisher = torch.rand_like(weight)
    kwargs = {
        "bits": 3,
        "sensitivity_percent": 2.0,
        "outlier_percent": 5.0,
        "max_iters": 12,
    }
    first = fit_squeezellm_weight(weight, fisher, **kwargs)
    second = fit_squeezellm_weight(weight, fisher, **kwargs)
    assert torch.equal(first.qweight, second.qweight)
    assert torch.equal(first.codebook, second.codebook)
    assert torch.equal(first.rows, second.rows)
    assert torch.equal(first.cols, second.cols)
    assert torch.equal(first.vals, second.vals)
    assert first.stats["nnz"] == first.nnz
    bpw = stored_bpw(6, 40, 3, nnz=first.nnz, include_bias=False)
    payload = (
        first.qweight.numel() * 4
        + first.codebook.numel() * 4
        + first.rows.numel() * 4
        + first.cols.numel() * 4
        + first.vals.numel() * 4
    )
    assert bpw == pytest.approx(8.0 * payload / (6 * 40))


def test_fit_rejects_invalid_inputs():
    weight = torch.randn(4, 8)
    fisher = torch.ones_like(weight)
    with pytest.raises(SqueezeLLMConfigError):
        fit_squeezellm_weight(weight, -fisher, bits=4)
    with pytest.raises(SqueezeLLMConfigError):
        fit_squeezellm_weight(weight, torch.full_like(fisher, float("nan")), bits=4)
    with pytest.raises(SqueezeLLMConfigError):
        fit_squeezellm_weight(weight[:, :4], fisher, bits=4)
    with pytest.raises(SqueezeLLMConfigError):
        fit_squeezellm_weight(torch.empty(0, 8), torch.empty(0, 8), bits=4)
    with pytest.raises(SqueezeLLMConfigError):
        fit_squeezellm_weight(weight, fisher, bits=4, max_iters=0)


def test_linear_pack_and_forward_matches_effective_weight():
    torch.manual_seed(7)
    linear = torch.nn.Linear(40, 6, bias=True)
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.4)
        linear.bias.normal_(0.0, 0.2)
    result = fit_squeezellm_weight(
        linear.weight.detach().float(),
        torch.rand_like(linear.weight),
        bits=3, sensitivity_percent=0.0, outlier_percent=5.0, max_iters=8,
    )
    module = SqueezeLLMLinear(
        bits=3, in_features=40, out_features=6, bias=True,
        backend=BACKEND.SQUEEZELLM_TORCH, format=FORMAT.SQUEEZELLM,
    )
    module.pack(linear=linear, squeezellm_result=result)
    module.post_init()
    x = torch.randn(5, 40)
    with torch.inference_mode():
        out = module(x)
        expected = torch.nn.functional.linear(
            x, module.dequantize_weight(), linear.bias
        )
    torch.testing.assert_close(out, expected, rtol=2e-5, atol=2e-5)
    assert out.dtype == x.dtype
    assert "weight" not in module.state_dict()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_fit_and_decode_on_cuda_matches_cpu():
    torch.manual_seed(13)
    weight = torch.randn(8, 36)
    fisher = torch.rand_like(weight) + 0.1
    kwargs = {
        "bits": 3,
        "sensitivity_percent": 2.0,
        "outlier_percent": 4.0,
        "max_iters": 10,
    }
    cpu_result = fit_squeezellm_weight(weight, fisher, **kwargs)
    cuda_weight = weight.cuda()
    cuda_fisher = fisher.cuda()
    first = fit_squeezellm_weight(cuda_weight, cuda_fisher, **kwargs)
    second = fit_squeezellm_weight(cuda_weight, cuda_fisher, **kwargs)
    assert torch.equal(first.qweight, second.qweight)
    assert torch.equal(first.codebook, second.codebook)
    assert torch.equal(first.rows, second.rows)
    assert torch.equal(first.cols, second.cols)
    assert torch.equal(first.vals, second.vals)
    assert first.qweight.device.type == "cuda"
    assert first.codebook.device.type == "cuda"
    decoded = decode_weight(
        first.qweight, first.codebook, first.rows, first.cols,
        first.vals, first.out_features, first.in_features, first.bits,
    )
    torch.testing.assert_close(decoded, first.quantized_weight, rtol=0, atol=0)
    # Device changes tiny reduction order only; both results reconstruct the
    # same source matrix within the format tolerance.
    cpu_decoded = decode_weight(
        cpu_result.qweight, cpu_result.codebook, cpu_result.rows,
        cpu_result.cols, cpu_result.vals, cpu_result.out_features,
        cpu_result.in_features, cpu_result.bits,
    )
    torch.testing.assert_close(decoded.cpu(), cpu_decoded, rtol=1e-4, atol=1e-4)
