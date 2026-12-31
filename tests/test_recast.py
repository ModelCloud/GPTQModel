# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ReCast config, kernel, codec, solver, and processor registration tests."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.looper.recast_processor import ReCastProcessor
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
from gptqmodel.quantization import recast
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    QuantizeConfig,
    ReCastConfig,
)
from gptqmodel.quantization.recast_codec import RECAST_LAYOUT_VERSION
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_config_defaults_and_validation():
    config = ReCastConfig()
    assert config.method is METHOD.RECAST
    assert config.format is FORMAT.RECAST
    assert config.bits == 2
    assert config.group_size == 128
    assert config.desc_act is False
    assert config.sym is True
    assert config.ternary is False
    assert config.quantizer == "gptq"
    assert config.steps == 1000
    assert config.prefix_width == 2
    assert config.micro_batch == 2
    assert config.learning_rate == pytest.approx(2e-5)
    assert config.token_floor == pytest.approx(1e-8)
    assert config.clip_min == pytest.approx(0.35)
    assert config.clip_max == pytest.approx(1.0)
    assert config.clip_step == pytest.approx(0.05)
    assert config.layout_version == RECAST_LAYOUT_VERSION
    assert config.damp_percent == pytest.approx(0.01)

    for bits in (2, 3, 4):
        assert ReCastConfig(bits=bits).bits == bits
    for bad in (1, 5, 8, 2.5, True):
        with pytest.raises(ValueError):
            ReCastConfig(bits=bad)
    for bad in (0, -2):
        with pytest.raises(ValueError):
            ReCastConfig(group_size=bad)
    assert ReCastConfig(group_size=-1).group_size == -1
    with pytest.raises(ValueError, match="desc_act"):
        ReCastConfig(desc_act=True)
    with pytest.raises(ValueError):
        ReCastConfig(ternary=True, bits=3)
    with pytest.raises(ValueError):
        ReCastConfig(ternary=True, sym=False)
    assert ReCastConfig(ternary=True, bits=2, sym=True).ternary is True
    assert ReCastConfig(sym=False, ternary=False).sym is False
    with pytest.raises(ValueError):
        ReCastConfig(layout_version="recast-uniform-v0")
    for field in ("steps", "prefix_width", "micro_batch"):
        with pytest.raises((TypeError, ValueError)):
            ReCastConfig(**{field: "bad"})
    for field, bad in (
        ("steps", -1),
        ("prefix_width", -1),
        ("micro_batch", 0),
        ("learning_rate", 0.0),
        ("token_floor", 0.0),
        ("clip_min", 0.0),
        ("clip_max", 0.3),
        ("clip_step", 0.0),
        ("damp_percent", -0.1),
        ("damp_auto_increment", -0.1),
    ):
        with pytest.raises(ValueError):
            ReCastConfig(**{field: bad})
    with pytest.raises(ValueError):
        ReCastConfig(quantizer="unknown")
    with pytest.raises((TypeError, ValueError)):
        ReCastConfig(ternary="yes")
    assert ReCastConfig(true_sequential=False).true_sequential is False


def test_clip_ratio_grid_from_config():
    assert recast.recast_clip_ratios(0.4, 0.9, 0.1) == pytest.approx(
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    assert recast.recast_clip_ratios(0.5, 0.5, 0.1) == pytest.approx([0.5])
    with pytest.raises(ValueError):
        recast.recast_clip_ratios(0.9, 0.4, 0.1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_collect_input_energies_averages_all_tokens(dtype):
    block = torch.nn.Sequential(
        torch.nn.Linear(4, 3, bias=False, dtype=dtype),
        torch.nn.Linear(3, 2, bias=False, dtype=dtype),
    )
    with torch.no_grad():
        block[0].weight.fill_(1.0)
        block[1].weight.fill_(1.0)
    batches = [
        [torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=dtype)],
        [torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], dtype=dtype)],
    ]
    energies = ReCastProcessor._collect_input_energies(
        block,
        ["0", "1"],
        batches,
        [{} for _ in batches],
        [None for _ in batches],
        [None for _ in batches],
        torch.device("cpu"),
    )
    # Linear0 sees three rows of [1, 2, 3, 4]; mean squares are [1, 4, 9, 16].
    torch.testing.assert_close(
        energies["0"],
        torch.tensor([1.0, 4.0, 9.0, 16.0]),
        rtol=0,
        atol=1e-6,
    )
    # Linear1 sees the same rows transformed by linear0: [10, 10, 10].
    torch.testing.assert_close(
        energies["1"],
        torch.tensor([100.0, 100.0, 100.0]),
        rtol=0,
        atol=1e-5,
    )


def test_config_serialization_and_factory_dispatch():
    config = ReCastConfig(
        bits=3,
        group_size=64,
        sym=False,
        quantizer="rtn",
        steps=8,
        prefix_width=1,
        micro_batch=1,
        learning_rate=1e-4,
        token_floor=1e-6,
        clip_min=0.4,
        clip_max=0.9,
        clip_step=0.1,
        damp_percent=0.02,
    )
    payload = config.to_dict()
    assert payload["method"] == "recast"
    assert payload["format"] == "recast"
    assert payload["layout_version"] == RECAST_LAYOUT_VERSION
    assert payload["quantizer"] == "rtn"
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, ReCastConfig)
    assert reloaded.to_dict() == payload

    direct = QuantizeConfig(method="recast", bits=2, group_size=128)
    assert isinstance(direct, ReCastConfig)


def test_dynamic_overrides_only_bits():
    config = ReCastConfig(bits=3, dynamic={r"+:.*down.*": {"bits": 2}})
    assert config.dynamic[r"+:.*down.*"]["bits"] == 2
    with pytest.raises(ValueError):
        ReCastConfig(dynamic={r"+:.*down.*": {"group_size": 64}})


def test_kernel_selection_and_declarations():
    for sym in (True, False):
        kernel = select_quant_linear(
            bits=2,
            group_size=128,
            desc_act=False,
            sym=sym,
            device=DEVICE.CPU,
            backend=BACKEND.AUTO,
            format=FORMAT.RECAST,
            quant_method=METHOD.RECAST,
            pack=True,
        )
        assert kernel is ReCastLinear
    assert ReCastLinear.CONSTRAINTS.methods == (METHOD.RECAST,)
    assert ReCastLinear.CONSTRAINTS.bits == (2, 3, 4)
    assert ReCastLinear.CONSTRAINTS.sym == (True, False)
    assert ReCastLinear.CONSTRAINTS.desc_act == (False,)
    assert ReCastLinear.CONSTRAINTS.backends == (BACKEND.RECAST_TORCH,)
    assert BACKEND.RECAST_TORCH.value == "recast_torch"
    assert any(cls is ReCastLinear for cls in iter_quant_linear_kernels())
    ReCastLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = ReCastLinear.validate(
        bits=2,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
    )
    assert ok and err is None
    for kwargs in (
        {"desc_act": True},
        {"group_size": 0},
        {"group_size": -2},
        {"bits": 5},
    ):
        args = {
            "bits": 2,
            "group_size": 128,
            "desc_act": False,
            "sym": True,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
        }
        args.update(kwargs)
        ok, err = ReCastLinear.validate(**args)
        assert not ok and isinstance(err, NotImplementedError), kwargs


def test_processor_plan_registration():
    config = ReCastConfig(bits=2, group_size=128)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.RECAST,
        pack_backend=BACKEND.RECAST_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.RECAST
    assert plan.format is FORMAT.RECAST
    assert plan.processors == (ProcessorStep.RECAST,)
    assert processor_class(ProcessorStep.RECAST) is ReCastProcessor
    assert ReCastProcessor.method is METHOD.RECAST
    assert ReCastProcessor.format is FORMAT.RECAST
    assert ReCastProcessor.name() == "recast"


@pytest.mark.parametrize("mode", ("signed", "asymmetric", "ternary"))
def test_task_quantize_and_pack(mode):
    torch.manual_seed(3)
    rows, columns, group_size = 6, 16, 8
    linear = torch.nn.Linear(columns, rows, bias=True)
    bits = 2
    weight = linear.weight.detach().to(torch.float32)
    h = torch.linspace(0.5, 2.0, columns, dtype=torch.float32)
    grid = recast.initialize_recast_grid(
        weight, h, bits=bits, group_size=group_size, mode=mode
    )
    result = recast.finalize_recast_quantization(
        weight,
        grid.scales,
        grid.zeros if mode == "asymmetric" else None,
        bits=bits,
        group_size=group_size,
        mode=mode,
        quantizer="rtn",
    )
    module = ReCastLinear(
        bits=bits,
        in_features=columns,
        out_features=rows,
        group_size=group_size,
        bias=True,
        format=FORMAT.RECAST,
        sym=mode != "asymmetric",
        recast_mode=mode,
    )
    module.pack(linear, recast_result=result)
    module.post_init()
    sample = torch.randn(4, columns)
    expected = torch.nn.functional.linear(
        sample, result.quantized_weight, linear.bias
    )
    torch.testing.assert_close(module(sample), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ("signed", "asymmetric", "ternary"))
def test_linear_forward_matches_decoded_weight_on_device(device, mode):
    torch.manual_seed(5)
    rows, columns, group_size, bits = 6, 16, 8, 2
    linear = torch.nn.Linear(columns, rows, bias=True).to(device)
    weight = linear.weight.detach().to(torch.float32)
    h = torch.linspace(0.5, 2.0, columns, dtype=torch.float32, device=device)
    grid = recast.initialize_recast_grid(
        weight, h, bits=bits, group_size=group_size, mode=mode
    )
    result = recast.finalize_recast_quantization(
        weight,
        grid.scales,
        grid.zeros if mode == "asymmetric" else None,
        bits=bits,
        group_size=group_size,
        mode=mode,
        quantizer="rtn",
    )
    module = ReCastLinear(
        bits=bits,
        in_features=columns,
        out_features=rows,
        group_size=group_size,
        bias=True,
        format=FORMAT.RECAST,
        sym=mode != "asymmetric",
        recast_mode=mode,
        device=device,
    ).to(device)
    module.pack(linear, recast_result=result)
    module.post_init()
    sample = torch.randn(4, columns, device=device, dtype=torch.float32)
    decoded = module.dequantize_weight(torch.float32)
    expected = torch.nn.functional.linear(sample, decoded, linear.bias)
    torch.testing.assert_close(module(sample), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tile_rows", [None, 2])
def test_forward_with_input_grad_does_not_save_decoded_weight(tile_rows):
    torch.manual_seed(11)
    rows, columns, group_size, bits = 5, 16, 8, 2
    linear = torch.nn.Linear(columns, rows, bias=True)
    weight = linear.weight.detach().to(torch.float32)
    h = torch.linspace(0.5, 2.0, columns, dtype=torch.float32)
    grid = recast.initialize_recast_grid(
        weight, h, bits=bits, group_size=group_size, mode="asymmetric"
    )
    result = recast.finalize_recast_quantization(
        weight,
        grid.scales,
        grid.zeros,
        bits=bits,
        group_size=group_size,
        mode="asymmetric",
        quantizer="rtn",
    )
    module = ReCastLinear(
        bits=bits,
        in_features=columns,
        out_features=rows,
        group_size=group_size,
        bias=True,
        format=FORMAT.RECAST,
        sym=False,
        recast_mode="asymmetric",
    )
    module.pack(linear, recast_result=result)
    module.post_init()
    module = module.eval()
    if tile_rows is not None:
        module.DECODE_TILE_VALUES = tile_rows * module.in_features
    x = torch.randn(2, columns, requires_grad=True)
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


def test_post_init_and_decode_reject_corrupted_scales():
    module = ReCastLinear(
        bits=2,
        in_features=4,
        out_features=2,
        group_size=-1,
        sym=True,
        recast_mode="signed",
        bias=False,
        format=FORMAT.RECAST,
    )
    module.post_init()
    module.recast_scales[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        module.post_init()
    with pytest.raises(ValueError, match="non-finite"):
        module.dequantize_weight()


@pytest.mark.parametrize("scale", (2.0**-26, 65536.0))
def test_pack_rejects_scale_outside_fp16_storage(scale):
    module = ReCastLinear(
        bits=2, in_features=4, out_features=2, group_size=-1,
        sym=True, recast_mode="signed",
    )
    scales = torch.ones((2, 1), dtype=torch.float32)
    result = recast.ReCastQuantResult(
        codes=torch.full((2, 1), 0xFF, dtype=torch.uint8),
        scales=scales,
        zeros=None,
        quantized_weight=torch.ones((2, 4)),
        in_features=4,
        out_features=2,
        bits=2,
        group_size=-1,
        mode="signed",
    )
    buffers = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    scales[-1, 0] = scale
    with pytest.raises(ValueError, match="finite and non-zero in float16"):
        module.pack(recast_result=result)
    for name, tensor in module.state_dict().items():
        assert torch.equal(tensor, buffers[name])

    scales[-1, 0] = 0.5
    module.pack(recast_result=result)
    assert torch.equal(module(torch.ones(1, 4)), torch.tensor([[4.0, 2.0]]))


def test_assign_state_dict_requires_fp16_recast_scales():
    module = ReCastLinear(bits=2, in_features=4, out_features=2, group_size=-1)
    state = module.state_dict()
    state["recast_scales"] = torch.full((2, 1), 1e100, dtype=torch.float64)
    module.load_state_dict(state, assign=True)
    with torch.no_grad(), pytest.raises(ValueError, match="scales must be float16"):
        module(torch.ones((1, 4)))
