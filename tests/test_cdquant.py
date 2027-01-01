# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from gptqmodel import (
    CalibrationConfig,
    OffloadConfig,
    QuantizeConfig,
    SinkTokenPolicy,
)
from gptqmodel.looper.cdquant_processor import CDQuantProcessor
from gptqmodel.looper.checkpoint_modules import packed_module_config, restore_packed_module
from gptqmodel.looper.checkpoint_store import CheckpointError
from gptqmodel.looper.checkpoint_tensor_schema import (
    capture_tensor_schema,
    restore_tensor_schema,
)
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import cdquant_tensor_rules
from gptqmodel.nn_modules.qlinear.cdquant import CDQuantLinear
from gptqmodel.quantization.cdquant import CDQuant
from gptqmodel.quantization.cdquant_codec import CDQUANT_LAYOUT_VERSION
from gptqmodel.quantization.config import (
    CDQUANT_VALID_BITS,
    FORMAT,
    METHOD,
    CDQuantConfig,
    Fallback,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def test_config_defaults_and_validation():
    config = CDQuantConfig()
    assert config.method is METHOD.CDQUANT
    assert config.format is FORMAT.CDQUANT
    assert config.bits == 3
    assert config.group_size == 128
    assert config.desc_act is False
    assert config.sym is False
    assert config.layout_version == CDQUANT_LAYOUT_VERSION
    assert config.damping == pytest.approx(0.01)

    assert CDQUANT_VALID_BITS == (2, 3, 4)
    for bits in CDQUANT_VALID_BITS:
        assert CDQuantConfig(bits=bits).bits == bits
    for bad in (1, 5, 8, 2.5, True):
        with pytest.raises(ValueError):
            CDQuantConfig(bits=bad)
    for bad in (0, -2):
        with pytest.raises(ValueError):
            CDQuantConfig(group_size=bad)
    assert CDQuantConfig(group_size=-1).group_size == -1
    assert CDQuantConfig(group_size=7).group_size == 7
    with pytest.raises(ValueError, match="sym"):
        CDQuantConfig(sym=True)
    with pytest.raises(ValueError, match="desc_act"):
        CDQuantConfig(desc_act=True)
    with pytest.raises(ValueError):
        CDQuantConfig(layout_version="cdquant-affine-v0")
    with pytest.raises(ValueError):
        CDQuantConfig(damping=-0.1)
    with pytest.raises(ValueError):
        CDQuantConfig(block_size=0)
    with pytest.raises(ValueError):
        CDQuantConfig(block_size=5)
    with pytest.raises(TypeError):
        CDQuantConfig(block_size="two")


def test_config_serialization_and_factory_dispatch():
    config = CDQuantConfig(
        bits=2,
        group_size=64,
        damping=0.02,
        cd_steps=12,
        bcd_steps=16,
        block_size=2,
        seed=11,
        analytical=False,
        scale_rounding="exact",
    )
    payload = config.to_dict()
    assert payload["method"] == "cdquant"
    assert payload["format"] == "cdquant"
    assert payload["layout_version"] == CDQUANT_LAYOUT_VERSION
    assert payload["damping"] == pytest.approx(0.02)
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, CDQuantConfig)
    assert reloaded.to_dict() == payload

    direct = QuantizeConfig(method="cdquant", bits=3, group_size=128)
    assert isinstance(direct, CDQuantConfig)


def test_dynamic_overrides_only_bits():
    config = CDQuantConfig(bits=3, dynamic={r"+:.*down.*": {"bits": 2}})
    assert config.dynamic[r"+:.*down.*"]["bits"] == 2
    with pytest.raises(ValueError):
        CDQuantConfig(dynamic={r"+:.*down.*": {"group_size": 64}})


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=3,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.CDQUANT,
        quant_method=METHOD.CDQUANT,
        pack=True,
    )
    assert kernel is CDQuantLinear
    assert CDQuantLinear.CONSTRAINTS.methods == (METHOD.CDQUANT,)
    assert CDQuantLinear.CONSTRAINTS.bits == (2, 3, 4)
    assert CDQuantLinear.CONSTRAINTS.sym == (False,)
    assert CDQuantLinear.CONSTRAINTS.desc_act == (False,)
    assert CDQuantLinear.CONSTRAINTS.backends == (BACKEND.CDQUANT_TORCH,)
    assert BACKEND.CDQUANT_TORCH.value == "cdquant_torch"
    assert any(cls is CDQuantLinear for cls in iter_quant_linear_kernels())
    CDQuantLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = CDQuantLinear.validate(
        bits=3, group_size=128, desc_act=False, sym=False,
        pack_dtype=torch.int32, dtype=torch.float32,
    )
    assert ok and err is None
    for kwargs in (
        {"sym": True},
        {"desc_act": True},
        {"group_size": 0},
        {"group_size": -2},
        {"bits": 5},
    ):
        args = {
            "bits": 3,
            "group_size": 128,
            "desc_act": False,
            "sym": False,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
        }
        args.update(kwargs)
        ok, err = CDQuantLinear.validate(**args)
        assert not ok and isinstance(err, NotImplementedError), kwargs


def test_processor_plan_registration():
    config = CDQuantConfig(bits=3, group_size=128)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.CDQUANT,
        pack_backend=BACKEND.CDQUANT_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.CDQUANT
    assert plan.format is FORMAT.CDQUANT
    assert plan.processors == (ProcessorStep.CDQUANT,)
    assert plan.checkpoint_supported is True
    assert processor_class(ProcessorStep.CDQUANT) is CDQuantProcessor
    assert CDQuantProcessor.method is METHOD.CDQUANT
    assert CDQuantProcessor.format is FORMAT.CDQUANT


def _linear_and_task(bits=3, group_size=16, rows=8, columns=32, seed=11):
    torch.manual_seed(seed)
    linear = torch.nn.Linear(columns, rows, bias=True)
    config = CDQuantConfig(bits=bits, group_size=group_size, cd_steps=columns, bcd_steps=columns)
    task = CDQuant(linear, config)
    inputs = torch.randn(64, columns)
    task.add_batch(inputs)
    result, duration, loss = task.quantize()
    return linear, inputs, task, result, duration, loss


@pytest.mark.parametrize("bits", CDQUANT_VALID_BITS)
def test_task_quantize_and_pack(bits):
    linear, inputs, task, result, duration, loss = _linear_and_task(
        bits=bits, group_size=16, rows=8, columns=32
    )
    assert task.nsamples == 64
    assert duration >= 0
    assert loss >= 0
    assert result.codes.dtype == torch.uint8
    assert result.scales.dtype == torch.float16
    assert result.offsets.dtype == torch.float16
    assert result.scales.shape == (8, 2)
    assert result.quantized_weight.shape == (8, 32)
    assert torch.isfinite(result.quantized_weight).all()

    module = CDQuantLinear(
        bits=bits,
        in_features=32,
        out_features=8,
        group_size=16,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    sample = inputs[:4]
    output = module(sample)
    expected = torch.nn.functional.linear(sample, result.quantized_weight, linear.bias)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)


def test_module_dequantize_and_state_has_no_dense_weight():
    linear, inputs, _, result, _, _ = _linear_and_task(
        bits=2, group_size=8, rows=6, columns=16
    )
    module = CDQuantLinear(
        bits=2,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    decoded = module.dequantize_weight(torch.float32)
    assert decoded.shape == (6, 16)
    torch.testing.assert_close(decoded, result.quantized_weight, rtol=0, atol=0)

    state_keys = set(module.state_dict().keys())
    assert {"cdquant_codes", "cdquant_scales", "cdquant_offsets", "bias"} <= state_keys
    for key, tensor in module.state_dict().items():
        assert tensor.shape != (6, 16), f"dense weight leaked into state key {key}"

    _ = module(inputs[:3])
    for key, tensor in module.state_dict().items():
        assert tensor.shape != (6, 16), f"forward retained dense weight in {key}"


@pytest.mark.parametrize("tile_rows", [None, 2])
def test_forward_with_input_grad_does_not_save_decoded_weight(tile_rows):
    linear, _, _, result, _, _ = _linear_and_task(
        bits=3, group_size=16, rows=7, columns=32
    )
    module = CDQuantLinear(
        bits=3,
        in_features=32,
        out_features=7,
        group_size=16,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    module = module.eval()
    if tile_rows is not None:
        module.DECODE_TILE_VALUES = tile_rows * module.in_features
    x = torch.randn(2, 32, requires_grad=True)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        out = module(x)
    assert out.numel() > 0
    assert out.grad_fn is None
    assert not out.requires_grad
    assert not saved_shapes
    with torch.no_grad():
        expected = module(x.detach())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_model_frame_weight_is_caller_owned_and_matches_decode():
    linear, _, _, result, _, _ = _linear_and_task(
        bits=2, group_size=8, rows=6, columns=16
    )
    module = CDQuantLinear(
        bits=2,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    assert module.supports_model_frame_weight() is True
    first = module.model_frame_weight(dtype=torch.float32)
    expected = module.dequantize_weight(torch.float32)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    first.add_(123.0)
    second = module.model_frame_weight(dtype=torch.float32)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)


def test_module_forward_fp16_and_empty_input():
    linear, inputs, _, result, _, _ = _linear_and_task(
        bits=3, group_size=8, rows=4, columns=16
    )
    module = CDQuantLinear(
        bits=3,
        in_features=16,
        out_features=4,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    half = inputs[:4].to(torch.float16)
    out = module(half)
    expected = torch.nn.functional.linear(
        half.float(), result.quantized_weight.float(), linear.bias.float()
    ).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    empty = torch.empty((0, 16), dtype=torch.float16)
    empty_out = module(empty)
    assert empty_out.shape == (0, 4)
    assert empty_out.dtype == torch.float16


def test_cdquant_pack_rejects_broadcast_payload_before_changing_buffers():
    linear, inputs, _, result, _, _ = _linear_and_task(bits=3, group_size=8, rows=4, columns=16)
    module = CDQuantLinear(bits=3, group_size=8, in_features=16, out_features=4, bias=True)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    with pytest.raises(ValueError, match="scales must have shape"):
        module.pack(linear, cdquant_result=replace(result, scales=result.scales[:1]))
    for name, tensor in module.state_dict().items():
        assert torch.equal(before[name], tensor)
    module.pack(linear, cdquant_result=result)
    module.post_init()
    expected = inputs.float() @ result.quantized_weight.float().T + linear.bias.float()
    torch.testing.assert_close(module(inputs), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="accelerator unavailable"
))])
def test_cdquant_forward_autocast_preserves_wide_bias_epilogue(device):
    module = CDQuantLinear(bits=2, group_size=-1, in_features=1, out_features=3, bias=True)
    module.DECODE_TILE_VALUES = 2
    module.cdquant_codes.fill_(1)
    module.cdquant_offsets.fill_(256)
    module.bias.copy_(torch.tensor([-256.0, -128.0, 0.0]))
    module.to(device)
    module.post_init()
    x = torch.ones((2, 1), dtype=torch.bfloat16, device=device)
    expected = torch.tensor([1.0, 129.0, 257.0], device=device).expand(2, 3).to(x.dtype)
    with torch.inference_mode():
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
        with torch.autocast(device, dtype=torch.bfloat16):
            torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_checkpoint_tensor_rules_and_restore():
    linear, _, _, result, _, _ = _linear_and_task(
        bits=3, group_size=8, rows=6, columns=16
    )
    module = CDQuantLinear(
        bits=3,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()

    rules = cdquant_tensor_rules(
        {
            "in_features": 16,
            "out_features": 6,
            "bits": 3,
            "group_size": 8,
            "bias": True,
        }
    )
    assert set(rules) == {
        "cdquant_codes",
        "cdquant_scales",
        "cdquant_offsets",
        "bias",
    }
    for name, rule in rules.items():
        tensor = getattr(module, name)
        assert rule.accepts(tuple(tensor.shape), tensor.dtype)


def test_checkpoint_restore_round_trip():
    linear, inputs, _, result, _, _ = _linear_and_task(
        bits=3, group_size=8, rows=6, columns=16
    )
    config = CDQuantConfig(bits=3, group_size=8)
    module = CDQuantLinear(
        bits=3,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    payload = packed_module_config(module, config, module_name="test.layer")
    restored = restore_packed_module(
        payload,
        name="test.layer",
        config=config,
        kernel=CDQuantLinear,
        lm_head_name=None,
    )
    restored.load_state_dict(module.state_dict(), assign=True)
    restored.post_init()
    assert torch.equal(restored(inputs[:3]), module(inputs[:3]))


def test_processor_captures_and_quantizes():
    linear, inputs, _, _, _, _ = _linear_and_task(bits=3, group_size=8, rows=4, columns=16)
    # Verify the task path can be driven by the processor's capture contract.
    task = CDQuant(linear, CDQuantConfig(bits=3, group_size=8))
    task.add_batch(inputs)
    assert task.fwd_counter == 1
    result, _, _ = task.quantize()
    assert result.codes.shape[0] == 4
    task.free()
    assert task.H2 is None


def test_processor_accepts_weighted_attention_sink_calibration():
    calibration = CalibrationConfig(
        attention_sink=[SinkTokenPolicy(weight=4.0)]
    )
    processor = CDQuantProcessor(
        tokenizer=None,
        qcfg=CDQuantConfig(bits=2, group_size=8),
        calibration=calibration,
    )
    assert processor.name() == "cdquant"


def test_task_row_weights_scale_hessian_rows():
    linear = torch.nn.Linear(8, 4, bias=False)
    task = CDQuant(linear, CDQuantConfig(bits=2, group_size=8))
    rows = torch.zeros((2, 8), dtype=torch.float32)
    rows[0, 0] = 1.0
    rows[1, 1] = 2.0
    weights = torch.tensor([4.0, 1.0], dtype=torch.float32)
    task.add_batch(rows, row_weights=weights)
    hessian = task.materialize_hessian()
    scaled = rows * weights.sqrt().unsqueeze(1)
    expected = scaled.T @ scaled
    torch.testing.assert_close(hessian, expected.double(), rtol=0, atol=0)
    assert task.nsamples == 2


def test_cdquant_weighted_capture_preserves_fp64_gram_and_prior_snapshot():
    task = CDQuant(torch.nn.Linear(2, 1), CDQuantConfig(group_size=2))
    rows = torch.tensor([[1.0, -1.5], [0.5, 2.0]], dtype=torch.bfloat16)
    weights = torch.tensor([0.3, 2.5], dtype=torch.float64)
    task.add_batch(rows, row_weights=weights)
    prior = task.materialize_hessian()
    expected_prior = rows.double().T @ (weights[:, None] * rows.double())
    torch.testing.assert_close(prior, expected_prior, rtol=1e-14, atol=1e-14)

    next_rows = torch.tensor([[3.0, -2.0]], dtype=torch.bfloat16)
    task.add_batch(next_rows)
    merged = task.materialize_hessian()
    assert task.nsamples == 3
    torch.testing.assert_close(merged, expected_prior + next_rows.double().T @ next_rows.double())
    torch.testing.assert_close(prior, expected_prior, rtol=1e-14, atol=1e-14)


def test_meta_construction_and_restore_keep_buffers_on_meta():
    config = CDQuantConfig(bits=3, group_size=8, offload=OffloadConfig(enabled=False))
    with torch.device("meta"):
        module = CDQuantLinear(
            bits=3,
            in_features=16,
            out_features=6,
            group_size=8,
            bias=True,
            register_buffers=True,
            format=FORMAT.CDQUANT,
        )
    assert module.state_dict()
    assert all(value.device.type == "meta" for value in module.state_dict().values())

    source = CDQuantLinear(
        bits=3,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        register_buffers=True,
        format=FORMAT.CDQUANT,
    )
    spec = packed_module_config(source, config, module_name="proj")
    restored = restore_packed_module(
        spec,
        name="proj",
        config=config,
        kernel=CDQuantLinear,
        lm_head_name="lm_head",
    )
    source_state = source.state_dict()
    restored_state = restored.state_dict()
    assert {
        key: (value.shape, value.dtype)
        for key, value in restored_state.items()
    } == {
        key: (value.shape, value.dtype)
        for key, value in source_state.items()
    }
    assert all(value.device.type == "meta" for value in restored_state.values())


def test_module_cast_preserves_checkpoint_buffer_dtypes():
    linear, _, _, result, _, _ = _linear_and_task(
        bits=3, group_size=8, rows=6, columns=16
    )
    module = CDQuantLinear(
        bits=3,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    )
    module.pack(linear, cdquant_result=result)
    module.post_init()
    before = {name: tensor.dtype for name, tensor in module.state_dict().items()}
    module.to(torch.bfloat16)
    after = {name: tensor.dtype for name, tensor in module.state_dict().items()}
    assert after == before
    assert module.cdquant_scales.dtype == torch.float16
    assert module.cdquant_offsets.dtype == torch.float16
    assert module.bias.dtype == torch.float32
    assert module.cdquant_codes.dtype == torch.uint8


def test_checkpoint_descriptor_rejects_illegal_buffer_dtype():
    config = CDQuantConfig(bits=3, group_size=8, offload=OffloadConfig(enabled=False))
    module = CDQuantLinear(
        bits=3,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        register_buffers=True,
        format=FORMAT.CDQUANT,
    )
    module_config = packed_module_config(module, config, module_name="proj")
    rules = CDQuantLinear.checkpoint_tensor_rules(module_config)
    assert rules["cdquant_scales"].accepts((6, 2), torch.float16)
    module.cdquant_scales = module.cdquant_scales.to(torch.float32)
    schema = capture_tensor_schema(module)
    with pytest.raises(CheckpointError):
        restore_tensor_schema(
            module,
            schema,
            kernel=CDQuantLinear,
            module_config=module_config,
            name="proj",
        )


def test_module_post_init_rejects_invalid_state():
    module = CDQuantLinear(
        bits=3,
        in_features=5,
        out_features=4,
        group_size=5,
        bias=True,
        register_buffers=True,
        format=FORMAT.CDQUANT,
    )
    module.post_init()
    assert torch.equal(module.dequantize_weight(), torch.zeros((4, 5)))

    module.cdquant_scales[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        module.post_init()
    with pytest.raises(ValueError, match="non-finite"):
        module.dequantize_weight()
    module.cdquant_scales[0, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        module.post_init()
    module.cdquant_scales[0, 0] = 1.0

    # 5 columns * 3 bits = 15 used bits; the final byte's top bit is padding.
    module.cdquant_codes[0, 1] = 0x80
    with pytest.raises(ValueError, match="padding"):
        module.post_init()
    module.cdquant_codes[0, 1] = 0

    module.bias[0] = float("inf")
    with pytest.raises(ValueError, match="bias"):
        module.post_init()


def test_task_rejects_empty_and_zero_signal():
    linear = torch.nn.Linear(8, 4, bias=False)
    task = CDQuant(linear, CDQuantConfig(bits=2, group_size=8, fallback=None))
    with pytest.raises(ValueError, match="sample|empty|calibration"):
        task.quantize()

    task2 = CDQuant(linear, CDQuantConfig(bits=2, group_size=8))
    task2.add_batch(torch.zeros(16, 8))
    result, _, _ = task2.quantize()
    assert result.stats["no_signal"] is True
    assert torch.isfinite(result.quantized_weight).all()


def test_cdquant_configured_fallback_quantizes_unobserved_module():
    linear = torch.nn.Linear(8, 4, bias=False)
    config = CDQuantConfig(bits=2, group_size=8, fallback=Fallback(threshold=1))
    task = CDQuant(linear, config)
    result, _, _ = task.quantize()
    assert result.stats["nsamples"] == 0
    assert result.stats["fallback"] is True
    assert torch.isfinite(result.quantized_weight).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
@pytest.mark.parametrize("device", ["cuda"])
def test_gpu_solver_and_module_forward(device):
    linear, inputs, _, result, _, _ = _linear_and_task(
        bits=2, group_size=8, rows=6, columns=16
    )
    module = CDQuantLinear(
        bits=2,
        in_features=16,
        out_features=6,
        group_size=8,
        bias=True,
        format=FORMAT.CDQUANT,
    ).to(device)
    module.pack(linear.to(device), cdquant_result=result)
    module.post_init()
    gpu_inputs = inputs[:4].to(device)
    out = module(gpu_inputs)
    expected = torch.nn.functional.linear(
        gpu_inputs.float(), result.quantized_weight.to(device), linear.bias.to(device)
    )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    gpu_weight = linear.weight.detach().to(device)
    gpu_h = (gpu_inputs.T @ gpu_inputs).double()
    from gptqmodel.quantization.cdquant import solve_cdquant_weight

    gpu_result = solve_cdquant_weight(
        gpu_weight,
        gpu_h,
        bits=2,
        group_size=8,
        damping=0.0,
        cd_steps=4,
        bcd_steps=4,
        block_size=2,
        seed=7,
        scale_dtype=torch.float16,
        work_dtype=torch.float32,
    )
    assert gpu_result.codes.device.type == "cuda"
    assert torch.isfinite(gpu_result.quantized_weight).all()


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("exact", [False, True])
def test_cdquant_zero_reference_projection_loss(bits, exact):
    linear = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 3.0]]) if not exact else torch.zeros_like(linear.weight))
    inputs = torch.tensor([[3.0, -1.0]])
    task = CDQuant(linear, CDQuantConfig(bits=bits, group_size=2, fallback=None))
    task.add_batch(inputs)
    result, _, loss = task.quantize()
    assert linear(inputs).item() == 0.0
    assert ((inputs @ result.quantized_weight.T).item() == 0.0) == exact
    assert (result.stats["projection_final"] == 0.0) == exact
    assert loss == (0.0 if exact else float("inf"))
