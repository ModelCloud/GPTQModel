# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""KronQ config, kernel contract, processor plan and checkpoint layout."""

import pytest
import torch

from gptqmodel import QuantizeConfig
from gptqmodel.looper.kronq_processor import KronQProcessor
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import kronq_tensor_rules
from gptqmodel.nn_modules.qlinear.kronq import KronQLinear
from gptqmodel.quantization.config import (
    FORMAT,
    KRONQ_LAYOUT_VERSION,
    KRONQ_VALID_BITS,
    METHOD,
    KronQConfig,
)
from gptqmodel.quantization.kronq_codec import KRONQ_LAYOUT_VERSION as CODEC_LAYOUT
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def test_config_defaults_and_validation():
    config = KronQConfig()
    assert config.method is METHOD.KRONQ
    assert config.format is FORMAT.KRONQ
    assert config.bits == 4
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is False
    assert config.damp_percent == pytest.approx(0.01)
    assert config.damp_auto_increment == pytest.approx(0.0)
    assert config.alpha == pytest.approx(0.25)
    assert config.block_size == 128
    assert config.seed == 0
    assert config.rotation == "hadamard"
    assert config.fisher_samples == 1
    assert config.drift_device == "cpu"
    assert config.layout_version == KRONQ_LAYOUT_VERSION == CODEC_LAYOUT == "kronq-v1"
    assert KRONQ_VALID_BITS == (2, 4)

    assert KronQConfig(bits=2).bits == 2
    assert KronQConfig(group_size=128, desc_act=True, alpha=0.0, rotation="none", fisher_samples=2)
    for bad in (1, 3, 5, 8, 2.5, True):
        with pytest.raises(ValueError):
            KronQConfig(bits=bad)
    for bad in (0, -2):
        with pytest.raises(ValueError):
            KronQConfig(group_size=bad)
    with pytest.raises(ValueError):
        KronQConfig(sym=True)
    with pytest.raises(ValueError):
        KronQConfig(layout_version="kronq-v0")
    with pytest.raises(ValueError):
        KronQConfig(alpha=-0.1)
    with pytest.raises(ValueError):
        KronQConfig(alpha=float("nan"))
    with pytest.raises(ValueError):
        KronQConfig(damp_percent=0.0)
    with pytest.raises(TypeError):
        KronQConfig(block_size="128")
    with pytest.raises(ValueError):
        KronQConfig(seed=-1)
    assert KronQConfig(seed=2**64 - 1).seed == 2**64 - 1
    with pytest.raises(ValueError, match="seed"):
        KronQConfig(seed=2**64)
    assert KronQConfig(rotation="none", seed=2**64).seed == 2**64
    with pytest.raises(TypeError):
        KronQConfig(desc_act="false")
    with pytest.raises(ValueError):
        KronQConfig(rotation="kron")
    with pytest.raises(ValueError):
        KronQConfig(fisher_samples=0)


def test_config_serialization_and_factory_dispatch():
    config = KronQConfig(
        bits=2,
        group_size=64,
        desc_act=True,
        alpha=0.5,
        block_size=64,
        seed=11,
        rotation="none",
        fisher_samples=2,
        drift_device="cpu",
    )
    payload = config.to_dict()
    assert payload["method"] == "kronq"
    assert payload["format"] == "kronq"
    assert payload["layout_version"] == "kronq-v1"
    assert payload["alpha"] == pytest.approx(0.5)
    assert payload["block_size"] == 64
    assert payload["seed"] == 11
    assert payload["fisher_samples"] == 2
    assert payload.get("rotation") is None
    assert payload["kronq_rotation"] == "none"
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, KronQConfig)
    assert reloaded.rotation == "none"
    assert reloaded.fisher_samples == 2
    assert reloaded.to_dict() == payload

    direct = QuantizeConfig(method="kronq", bits=4, group_size=-1)
    assert isinstance(direct, KronQConfig)
    assert direct.bits == 4


def test_dynamic_overrides_only_bits():
    config = KronQConfig(bits=4, dynamic={r"+:.*down.*": {"bits": 2}})
    assert config.dynamic[r"+:.*down.*"]["bits"] == 2
    with pytest.raises((ValueError, TypeError)):
        KronQConfig(dynamic={r"+:.*down.*": {"group_size": 64}})
    with pytest.raises((ValueError, TypeError)):
        KronQConfig(dynamic={r"+:.*down.*": {"bits": 3}})


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.KRONQ,
        quant_method=METHOD.KRONQ,
        pack=True,
    )
    assert kernel is KronQLinear
    assert KronQLinear.CONSTRAINTS.methods == (METHOD.KRONQ,)
    assert KronQLinear.CONSTRAINTS.bits == (2, 4)
    assert KronQLinear.CONSTRAINTS.sym == (False,)
    assert KronQLinear.CONSTRAINTS.desc_act == (False, True)
    assert KronQLinear.CONSTRAINTS.backends == (BACKEND.KRONQ_TORCH,)
    assert BACKEND.KRONQ_TORCH.value == "kronq_torch"
    assert any(cls is KronQLinear for cls in iter_quant_linear_kernels())
    KronQLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = KronQLinear.validate(
        bits=4, group_size=128, desc_act=True, sym=False,
        in_features=16, out_features=8,
        pack_dtype=torch.int32, dtype=torch.float32,
    )
    assert ok and err is None
    for kwargs in (
        {"sym": True},
        {"group_size": 0},
        {"group_size": -2},
        {"bits": 3},
        {"in_features": 7, "bits": 4},
        {"in_features": 6, "bits": 2},
    ):
        args = {
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
            "sym": False,
            "in_features": 16,
            "out_features": 8,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
        }
        args.update(kwargs)
        ok, err = KronQLinear.validate(**args)
        assert not ok and isinstance(err, NotImplementedError), kwargs


def test_processor_plan_registration():
    config = KronQConfig(bits=4, group_size=-1)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.KRONQ,
        pack_backend=BACKEND.KRONQ_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.KRONQ
    assert plan.format is FORMAT.KRONQ
    assert plan.processors == (ProcessorStep.NATIVE, ProcessorStep.KRONQ)
    # The native capture stream cannot be checkpointed for mid-run resume.
    assert plan.checkpoint_supported is False
    assert processor_class(ProcessorStep.KRONQ) is KronQProcessor
    assert KronQProcessor.method is METHOD.KRONQ
    assert KronQProcessor.format is FORMAT.KRONQ

    zero_drift = QuantizationRunPlan.build(
        KronQConfig(bits=4, alpha=0.0),
        format_code=FORMAT.KRONQ,
        pack_backend=BACKEND.KRONQ_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert zero_drift.processors == (ProcessorStep.KRONQ,)
    assert zero_drift.checkpoint_supported is True


def test_checkpoint_tensor_rules_and_linear_buffers():
    module = KronQLinear(
        bits=4, in_features=8, out_features=4, group_size=-1,
        desc_act=False, bias=True, rotation="hadamard",
        backend=BACKEND.KRONQ_TORCH, format=FORMAT.KRONQ,
    )
    assert module.kronq_codes.dtype == torch.uint8
    assert module.kronq_codes.shape == (4, 4)
    assert module.kronq_scale.dtype == torch.float16
    assert module.kronq_scale.shape == (4, 1)
    assert module.kronq_zero.dtype == torch.float16
    assert module.kronq_input_mul.shape == (8,)
    assert module.kronq_input_mul.dtype == torch.float16
    assert module.kronq_output_mul.shape == (4,)
    assert module.kronq_output_mul.dtype == torch.float16
    assert module.bias.dtype == torch.float32
    assert "kronq_gid" not in module.state_dict()
    assert "weight" not in module.state_dict()
    assert "kronq_gid" in module.CHECKPOINT_EXACT_DTYPE_BUFFERS
    assert "kronq_codes" in module.CHECKPOINT_REQUIRED_BUFFERS

    rules = kronq_tensor_rules({
        "in_features": 8, "out_features": 4, "bits": 4,
        "group_size": -1, "bias": True, "rotation": "hadamard",
    })
    assert set(rules) == {
        "kronq_codes", "kronq_scale", "kronq_zero",
        "kronq_input_mul", "kronq_output_mul", "bias",
    }
    assert rules["kronq_codes"].accepts((4, 4), torch.uint8)
    assert rules["bias"].accepts((4,), torch.float32)
    grouped = kronq_tensor_rules({
        "in_features": 8, "out_features": 4, "bits": 2,
        "group_size": 4, "bias": False, "rotation": "none",
    })
    assert "kronq_gid" in grouped
    assert grouped["kronq_gid"].accepts((8,), torch.int32)
    assert grouped["kronq_scale"].accepts((4, 2), torch.float16)


def test_linear_pack_and_forward_matches_effective_weight():
    torch.manual_seed(5)
    linear = torch.nn.Linear(12, 4, bias=True)
    from gptqmodel.quantization.kronq import solve_kronq_weight

    w = linear.weight.data.float()
    h = torch.eye(12) * 3.0
    c = torch.randn(12, 12) * 0.01
    g = torch.eye(4) * 2.0
    result = solve_kronq_weight(
        w, h, c, g, bits=4, group_size=-1, damp_percent=0.01,
        damp_auto_increment=0.0, alpha=0.25, block_size=128,
        desc_act=False, rotation="hadamard", seed=3, module_name="test.q",
    )
    module = KronQLinear(
        bits=4, in_features=12, out_features=4, group_size=-1,
        desc_act=False, bias=True, rotation="hadamard",
        backend=BACKEND.KRONQ_TORCH, format=FORMAT.KRONQ,
    )
    module.pack(linear=linear, kronq_result=result)
    module.post_init()
    x = torch.randn(5, 12)
    with torch.inference_mode():
        out = module(x)
        expected = torch.nn.functional.linear(x, result.quantized_weight, linear.bias)
    torch.testing.assert_close(out, expected, rtol=2e-5, atol=2e-5)
    assert out.dtype == x.dtype
    assert torch.equal(module.kronq_codes, result.codes)
    assert torch.equal(module.kronq_input_mul, result.input_mul)
    assert torch.equal(module.kronq_output_mul, result.output_mul)
    assert torch.equal(module.bias, linear.bias.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
@pytest.mark.parametrize("device", ["cuda"])
def test_gpu_solver_and_module_forward(device):
    torch.manual_seed(9)
    linear = torch.nn.Linear(16, 8, bias=True).to(device)
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.2)
        linear.bias.normal_(0.0, 0.2)
    h = torch.eye(16, device=device) * 3.0
    c = torch.randn(16, 16, device=device) * 0.01
    g = torch.eye(8, device=device) * 2.0
    from gptqmodel.quantization.kronq import solve_kronq_weight

    result = solve_kronq_weight(
        linear.weight.detach().float(), h, c, g,
        bits=4, group_size=8, damp_percent=0.01, damp_auto_increment=0.0,
        alpha=0.25, block_size=8, desc_act=False, rotation="hadamard",
        seed=4, module_name="test.q",
    )
    assert result.codes.device.type == "cuda"
    module = KronQLinear(
        bits=4, in_features=16, out_features=8, group_size=8,
        desc_act=False, bias=True, rotation="hadamard",
        backend=BACKEND.KRONQ_TORCH, format=FORMAT.KRONQ,
    ).to(device)
    module.pack(linear=linear, kronq_result=result)
    module.post_init()
    x = torch.randn(5, 16, device=device)
    with torch.inference_mode():
        out = module(x)
        expected = torch.nn.functional.linear(x, result.quantized_weight, linear.bias)
    torch.testing.assert_close(out, expected, rtol=2e-5, atol=2e-5)
    assert out.dtype == x.dtype


def test_linear_forward_dtype_lock_and_empty_rows():
    torch.manual_seed(6)
    linear = torch.nn.Linear(8, 4, bias=False)
    from gptqmodel.quantization.kronq import solve_kronq_weight

    result = solve_kronq_weight(
        linear.weight.data.float(), torch.eye(8), None, None,
        bits=2, group_size=4, damp_percent=0.01, damp_auto_increment=0.0,
        alpha=0.0, block_size=128, desc_act=False, rotation="none",
        seed=0, module_name="test.q",
    )
    module = KronQLinear(
        bits=2, in_features=8, out_features=4, group_size=4,
        desc_act=False, bias=False, rotation="none",
        backend=BACKEND.KRONQ_TORCH, format=FORMAT.KRONQ,
    )
    module.pack(linear=linear, kronq_result=result)
    module.post_init()
    empty = module(torch.empty((0, 8), dtype=torch.float32))
    assert empty.shape == (0, 4) and empty.dtype == torch.float32
    x = torch.randn(3, 8)
    out = module(x)
    assert out.dtype == torch.float32
    with pytest.raises(RuntimeError):
        module(torch.randn(2, 7))
    # Casting after the first forward must raise (forward dtype contract).
    with pytest.raises(Exception):
        module.to(torch.float16)


def test_linear_input_gradient_does_not_save_decoded_tiles():
    module = KronQLinear(bits=4, in_features=8, out_features=5, rotation="none")
    module.DECODE_TILE_VALUES = 16
    module.kronq_codes.copy_(torch.arange(20, dtype=torch.uint8).reshape(5, 4) + 16)
    module.kronq_scale.fill_(0.5)
    module.kronq_zero.fill_(3)
    module.post_init()

    x = torch.arange(24, dtype=torch.float32).reshape(3, 8).requires_grad_(True)
    packed = module.kronq_codes.to(torch.int32)
    codes = torch.stack((packed % 16, packed // 16), dim=-1).reshape(5, 8)
    weight = (codes.float() - 3) * 0.5
    upstream = torch.arange(1, 16, dtype=torch.float32).reshape(3, 5)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        out = module(x)
    torch.testing.assert_close(out, x @ weight.T)
    torch.testing.assert_close(torch.autograd.grad(out, x, upstream)[0], upstream @ weight)
    assert (8, 2) not in saved_shapes
    assert (8, 1) not in saved_shapes
