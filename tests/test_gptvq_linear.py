# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.checkpoint_modules import (
    packed_module_config,
    restore_packed_module,
)
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import gptvq_tensor_rules
from gptqmodel.nn_modules.qlinear.gptvq import GPTVQLinear
from gptqmodel.quantization.config import FORMAT, METHOD, GPTVQConfig
from gptqmodel.quantization.gptvq import GPTVQQuantResult
from gptqmodel.quantization.gptvq_codec import (
    GPTVQ_CODEBOOK_SIZE,
    GPTVQ_GROUP_BYTES,
    GPTVQ_LAYOUT_VERSION,
    gptvq_group_count,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def _oracle_decode(
    packed: torch.Tensor,
    table: torch.Tensor,
    scale: torch.Tensor,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Independent decode of the ``gptvq-d2-v1`` packed layout."""

    groups = packed.shape[0]
    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    indices = torch.stack((low, high), dim=-1).reshape(groups, 8, 128)
    centroids = table.to(dtype) * scale.to(dtype)[:, None, None]
    gather_index = indices.reshape(groups, 1024, 1).expand(-1, -1, 2)
    values = torch.gather(centroids, 1, gather_index)
    values = values.reshape(groups, 8, 256)
    row_blocks = out_features // 8
    col_blocks = in_features // 256
    blocks = values.reshape(row_blocks, col_blocks, 8, 256)
    return blocks.permute(0, 2, 1, 3).reshape(out_features, in_features).contiguous()


def _synthetic_result(
    out_features: int,
    in_features: int,
    *,
    seed: int = 7,
    quantized_weight: bool = True,
    device: str = "cpu",
) -> GPTVQQuantResult:
    torch.manual_seed(seed)
    groups = gptvq_group_count(out_features, in_features)
    indices = torch.randint(
        0, 256, (groups, GPTVQ_GROUP_BYTES), dtype=torch.uint8, device=device
    )
    codebook = torch.randint(
        -127, 128, (groups, GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8, device=device
    )
    codebook_scale = (
        torch.rand(groups, dtype=torch.float32, device=device) * 0.05 + 0.01
    )
    decoded = _oracle_decode(indices, codebook, codebook_scale, out_features, in_features, torch.float32)
    return GPTVQQuantResult(
        indices=indices,
        codebook=codebook,
        codebook_scale=codebook_scale,
        quantized_weight=decoded if quantized_weight else None,
        in_features=in_features,
        out_features=out_features,
        bits=2,
        group_size=2048,
        group_rows=8,
        group_columns=256,
        vector_size=2,
        index_bits=4,
        layout_version=GPTVQ_LAYOUT_VERSION,
        stats={"damp": 0.01},
    )


def _packed_module(
    out_features: int = 16,
    in_features: int = 256,
    *,
    bias: bool = True,
    seed: int = 7,
    device: str = "cpu",
):
    linear = torch.nn.Linear(in_features, out_features, bias=bias, device=device)
    if bias:
        with torch.no_grad():
            linear.bias.copy_(torch.linspace(-3.0, 3.0, out_features))
    result = _synthetic_result(
        out_features, in_features, seed=seed, device=device
    )
    module = GPTVQLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        format=FORMAT.GPTVQ,
    ).to(device)
    module.pack(linear, gptvq_result=result)
    module.post_init()
    return module, linear, result


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _ScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "aten._local_scalar_dense.default":
            self.reads += 1
        return func(*args, **(kwargs or {}))


class _MatmulRecorder(TorchDispatchMode):
    def __init__(self):
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) in ("aten.mm.default", "aten.addmm.default"):
            self.calls += 1
        return func(*args, **(kwargs or {}))


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=2,
        group_size=2048,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTVQ,
        quant_method=METHOD.GPTVQ,
        pack=True,
        in_features=256,
        out_features=8,
    )
    assert kernel is GPTVQLinear
    assert GPTVQLinear.CONSTRAINTS.backends == (BACKEND.GPTVQ_TORCH,)
    assert GPTVQLinear.CONSTRAINTS.methods == (METHOD.GPTVQ,)
    assert GPTVQLinear.CONSTRAINTS.formats == {FORMAT.GPTVQ: 100}
    assert GPTVQLinear.CONSTRAINTS.bits == (2,)
    assert GPTVQLinear.CONSTRAINTS.desc_act == (False,)
    assert GPTVQLinear.CONSTRAINTS.sym == (True,)
    assert GPTVQLinear.CONSTRAINTS.in_features_divisible_by == (256,)
    assert GPTVQLinear.CHECKPOINT_REQUIRED_BUFFERS == (
        "gptvq_indices",
        "gptvq_codebook",
        "gptvq_codebook_scale",
    )
    assert BACKEND.GPTVQ_TORCH.value == "gptvq_torch"
    assert any(cls is GPTVQLinear for cls in iter_quant_linear_kernels())
    GPTVQLinear.verify_supports_params()


def test_kernel_validation_and_constructor_reject_unsupported_options():
    ok, err = GPTVQLinear.validate(
        bits=2,
        group_size=2048,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        in_features=256,
        out_features=8,
    )
    assert ok and err is None

    base = {
        "bits": 2,
        "group_size": 2048,
        "desc_act": False,
        "sym": True,
        "pack_dtype": torch.int32,
        "dtype": torch.float32,
        "in_features": 256,
        "out_features": 8,
    }
    for override in (
        {"desc_act": True},
        {"sym": False},
        {"group_size": 1024},
        {"vector_size": 4},
        {"index_bits": 8},
        {"group_columns": 512},
        {"group_rows": 4},
        {"bits": 4},
        {"in_features": 128},
        {"out_features": 4},
    ):
        args = dict(base)
        args.update(override)
        ok, err = GPTVQLinear.validate(**args)
        assert not ok and isinstance(err, NotImplementedError), override

    for override in (
        {"desc_act": True},
        {"sym": False},
        {"group_size": 1024},
        {"vector_size": 4},
        {"index_bits": 8},
        {"group_columns": 512},
        {"group_rows": 4},
        {"bits": 4},
        {"in_features": 128},
        {"out_features": 4},
    ):
        args = {
            "bits": 2,
            "in_features": 256,
            "out_features": 8,
        }
        args.update(override)
        with pytest.raises(NotImplementedError):
            GPTVQLinear(**args)

    with pytest.raises(ValueError):
        GPTVQLinear(bits=2, in_features=0, out_features=8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("out_features", "in_features"),
    [(8, 256), (16, 256), (16, 512)],
)
def test_pack_and_forward_match_oracle(dtype, out_features, in_features):
    module, linear, result = _packed_module(out_features=out_features, in_features=in_features)
    torch.manual_seed(11)
    x = torch.randn(2, 3, in_features)
    decoded = _oracle_decode(
        result.indices,
        result.codebook,
        result.codebook_scale,
        out_features,
        in_features,
        torch.float32,
    )
    x_typed = x.to(dtype)
    expected = (torch.nn.functional.linear(x_typed.to(torch.float32), decoded) + linear.bias).to(dtype)
    out = module(x_typed)
    assert out.shape == (2, 3, out_features)
    assert out.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_pack_and_forward_match_oracle_on_device(device, dtype):
    module, linear, result = _packed_module(
        out_features=16, in_features=256, device=device
    )
    torch.manual_seed(11)
    x = torch.randn(2, 3, 256, device=device).to(dtype)
    decoded = _oracle_decode(
        result.indices,
        result.codebook,
        result.codebook_scale,
        16,
        256,
        torch.float32,
    )
    expected = (torch.nn.functional.linear(x.float(), decoded) + linear.bias).to(dtype)
    out = module(x)
    assert out.dtype == dtype
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_prefill_chunked_forward_matches_fp64_oracle(device, dtype):
    out_features, in_features = 128, 4096
    module, linear, result = _packed_module(
        out_features=out_features,
        in_features=in_features,
        bias=True,
        seed=29,
        device=device,
    )
    rows = 1024
    x = torch.randn(
        (rows, in_features),
        generator=torch.Generator(device=device).manual_seed(31),
        dtype=dtype,
        device=device,
    )
    decoded64 = _oracle_decode(
        result.indices,
        result.codebook,
        result.codebook_scale,
        out_features,
        in_features,
        torch.float64,
    )
    expected = (
        x.to(torch.float64) @ decoded64.transpose(0, 1)
        + linear.bias.detach().to(torch.float64)
    ).to(dtype)
    recorder = _MatmulRecorder()
    with torch.no_grad():
        with recorder:
            out = module(x)
    # Low-precision prefill splits the 1024-row batch into two 512-row chunks;
    # FP32 input needs no widening and keeps one GEMM.
    assert recorder.calls == (1 if dtype == torch.float32 else 2)
    assert out.shape == (rows, out_features)
    assert out.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=5e-4)
    else:
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("tile_values", [2048, 1 << 20])
def test_forward_tiles_and_bias_added_once(tile_values):
    module, linear, result = _packed_module(out_features=16, in_features=512)
    module.DECODE_TILE_VALUES = tile_values
    torch.manual_seed(13)
    x = torch.randn(5, 512)
    decoded = _oracle_decode(
        result.indices,
        result.codebook,
        result.codebook_scale,
        16,
        512,
        torch.float32,
    )
    expected = torch.nn.functional.linear(x, decoded) + linear.bias
    # A double bias addition is far outside this tolerance.
    twice = expected + linear.bias
    out = module(x)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(out, twice, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_empty_batch_preserves_dtype_and_shape(dtype):
    module, _, _ = _packed_module(out_features=8, in_features=256)
    empty = torch.empty((0, 3, 256), dtype=dtype)
    out = module(empty)
    assert out.shape == (0, 3, 8)
    assert out.dtype == dtype
    assert out.numel() == 0


def test_forward_rejects_wrong_input_width():
    module, _, _ = _packed_module(out_features=8, in_features=256)
    with pytest.raises(RuntimeError, match="expected input width"):
        module(torch.ones(2, 257))
    with pytest.raises(RuntimeError, match="input width"):
        module(torch.empty(0, 257))


def test_forward_dtype_contract():
    module, _, _ = _packed_module(out_features=8, in_features=256)
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    out = module(x)
    assert out.dtype == torch.bfloat16

    with pytest.raises(RuntimeError, match="after the module was first called"):
        module(torch.ones(2, 256, dtype=torch.float16))

    with pytest.raises(RuntimeError, match="cannot change"):
        module.to(torch.float16)


def test_forward_autocast_matches_eager_fp32_epilogue():
    module, _, _ = _packed_module(out_features=16, in_features=256)
    x = torch.randn(4, 256)
    eager = module(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = module(x)
    torch.testing.assert_close(under_autocast, eager, rtol=0, atol=0)


def test_no_dense_weight_retained_after_pack_and_forward():
    module, _, _ = _packed_module(out_features=16, in_features=512)
    x = torch.randn(3, 512)
    _ = module(x)
    _ = module(torch.randn(2, 5, 512))

    assert set(module.state_dict()) == {
        "gptvq_indices",
        "gptvq_codebook",
        "gptvq_codebook_scale",
        "bias",
    }
    for name, tensor in module.state_dict().items():
        assert tuple(tensor.shape) != (16, 512), f"dense weight leaked into {name}"
    for name, value in vars(module).items():
        if isinstance(value, torch.Tensor):
            assert tuple(value.shape) != (16, 512), f"dense weight leaked into {name}"
    assert not hasattr(module, "weight")
    assert module.clear_weight_cache() is None


@pytest.mark.parametrize("tile_values", [8 * 256, 16 * 256])
def test_forward_does_not_save_decoded_weights_for_backward(monkeypatch, tile_values):
    monkeypatch.setattr(GPTVQLinear, "DECODE_TILE_VALUES", tile_values)
    module, _, _ = _packed_module(out_features=16, in_features=256)
    x = torch.randn(2, 256, requires_grad=True)
    with torch.no_grad():
        expected = module(x)
    saved_tensors = []

    def collect(tensor):
        saved_tensors.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(collect, lambda tensor: tensor):
        actual = module(x)
    assert not saved_tensors
    assert actual.grad_fn is None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dequantize_weight_and_model_frame_weight_export():
    module, _, result = _packed_module(out_features=16, in_features=512)
    oracle64 = _oracle_decode(
        result.indices,
        result.codebook,
        result.codebook_scale,
        16,
        512,
        torch.float64,
    )
    decoded32 = module.dequantize_weight()
    torch.testing.assert_close(decoded32, oracle64.to(torch.float32), rtol=0, atol=0)
    decoded64 = module.dequantize_weight(torch.float64)
    torch.testing.assert_close(decoded64, oracle64, rtol=0, atol=0)
    decoded16 = module.dequantize_weight(torch.float16)
    torch.testing.assert_close(decoded16, oracle64.to(torch.float16), rtol=0, atol=0)

    first = module.model_frame_weight()
    torch.testing.assert_close(first, decoded32, rtol=0, atol=0)
    first.add_(100.0)
    second = module.model_frame_weight()
    torch.testing.assert_close(second, decoded32, rtol=0, atol=0)


def test_checkpoint_tensor_rules_and_restore():
    module, _, _ = _packed_module(out_features=16, in_features=512)
    rules = gptvq_tensor_rules(
        {
            "in_features": 512,
            "out_features": 16,
            "bits": 2,
            "group_size": 2048,
            "group_rows": 8,
            "group_columns": 256,
            "vector_size": 2,
            "bias": True,
        }
    )
    assert set(rules) == {
        "gptvq_indices",
        "gptvq_codebook",
        "gptvq_codebook_scale",
        "bias",
    }
    assert (
        GPTVQLinear.checkpoint_tensor_rules(
            {
                "in_features": 512,
                "out_features": 16,
                "bits": 2,
                "group_size": 2048,
                "group_rows": 8,
                "group_columns": 256,
                "vector_size": 2,
                "bias": True,
            }
        )
        == rules
    )
    for name, rule in rules.items():
        tensor = getattr(module, name)
        assert rule.accepts(tuple(tensor.shape), tensor.dtype)

    config = GPTVQConfig()
    payload = packed_module_config(module, config, module_name="test.layer")
    restored = restore_packed_module(
        payload,
        name="test.layer",
        config=config,
        kernel=GPTVQLinear,
        lm_head_name=None,
    )
    restored.load_state_dict(module.state_dict(), assign=True)
    restored.post_init()
    x = torch.randn(4, 512)
    torch.testing.assert_close(restored(x), module(x), rtol=0, atol=0)


def test_meta_construction_and_loaded_state_validation():
    with torch.device("meta"):
        meta = GPTVQLinear(
            bits=2,
            in_features=256,
            out_features=8,
            bias=True,
            register_buffers=True,
        )
    assert meta.gptvq_indices.is_meta
    assert meta.gptvq_codebook.is_meta
    assert meta.gptvq_codebook_scale.is_meta
    meta.post_init()

    module, _, _ = _packed_module(out_features=8, in_features=256)

    bad_scale = module.state_dict()
    bad_scale["gptvq_codebook_scale"] = torch.zeros_like(bad_scale["gptvq_codebook_scale"])
    module.load_state_dict(bad_scale, assign=True)
    with pytest.raises(ValueError, match="nonzero"):
        module.post_init()

    bad_dtype = _packed_module(out_features=8, in_features=256)[0]
    state = bad_dtype.state_dict()
    state["gptvq_indices"] = state["gptvq_indices"].to(torch.int16)
    bad_dtype.load_state_dict(state, assign=True)
    with pytest.raises(ValueError, match="uint8"):
        bad_dtype(torch.ones(1, 256))

    bad_shape = _packed_module(out_features=8, in_features=256)[0]
    bad_shape.gptvq_codebook = torch.zeros((1, 15, 2), dtype=torch.int8, device=bad_shape.gptvq_codebook.device)
    with pytest.raises(ValueError, match="shape"):
        bad_shape.post_init()

    bad_bias = _packed_module(out_features=8, in_features=256)[0]
    bad_bias.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="bias must be finite"):
        bad_bias.post_init()


def test_pack_rejects_invalid_result_without_mutating_buffers():
    module, linear, result = _packed_module(out_features=8, in_features=256)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}

    bad_results = (
        replace(result, indices=result.indices[:, :511]),
        replace(result, codebook=result.codebook[:, :15]),
        replace(
            result,
            codebook_scale=torch.zeros_like(result.codebook_scale),
        ),
        replace(result, bits=4),
        replace(result, group_rows=4),
        replace(result, layout_version="gptvq-d2-v0"),
    )
    for bad in bad_results:
        with pytest.raises(ValueError):
            module.pack(linear, gptvq_result=bad)
        for name, tensor in module.state_dict().items():
            assert torch.equal(tensor, before[name]), name


def test_pack_rejects_non_finite_or_inexact_bias_without_mutating_buffers():
    module, _, result = _packed_module(out_features=8, in_features=256)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}

    bad_bias = torch.nn.Linear(256, 8, bias=True)
    with torch.no_grad():
        bad_bias.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="bias must be finite"):
        module.pack(bad_bias, gptvq_result=result)

    wide_bias = torch.nn.Linear(256, 8, bias=True, dtype=torch.float64)
    with torch.no_grad():
        wide_bias.bias.zero_()
        wide_bias.bias[0] = 1.0 + 2.0**-40
    with pytest.raises(ValueError, match="stored exactly as float32"):
        module.pack(wide_bias, gptvq_result=result)

    for name, tensor in module.state_dict().items():
        assert torch.equal(tensor, before[name]), name


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_first_forward_rejects_noncanonical_assigned_bias(dtype):
    module = _packed_module(out_features=8)[0]
    state = module.state_dict()
    state["bias"] = state["bias"].to(dtype)
    module.load_state_dict(state, assign=True)
    with pytest.raises(ValueError, match="bias must be float32"):
        module(torch.ones(1, 256))


@pytest.mark.parametrize("device", DEVICES)
def test_forward_tiles_without_revalidating_codebook(device):
    module, _, _ = _packed_module(out_features=16, in_features=256, device=device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(4, 256, device=device)
    with torch.no_grad():
        expected = module(x)
        recorder = _ScalarReadRecorder()
        with recorder:
            actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert recorder.reads == 0


@pytest.mark.parametrize("damage", ["zero", "nan", "overflow"])
def test_loaded_damaged_codebook_is_rejected_before_tile_decode(damage):
    module, _, _ = _packed_module(out_features=8, in_features=256)
    state = module.state_dict()
    scale = state["gptvq_codebook_scale"].clone()
    if damage == "zero":
        scale.zero_()
    elif damage == "nan":
        scale[0] = float("nan")
    else:
        scale[0] = torch.finfo(torch.float32).max
    state["gptvq_codebook_scale"] = scale
    module.load_state_dict(state, assign=True)
    with pytest.raises(ValueError):
        module(torch.ones(1, 256))
