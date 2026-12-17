# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact-duplicate helpers consolidated onto one owner.

Each test checks the owner's observable contract and that the former duplicate
sites resolve to the same object, so the helper cannot silently fork again.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


def test_normalize_group_size_single_owner():
    from gptqmodel.quantization.paro.optimization import _normalize_group_size as consumer
    from gptqmodel.utils.paro import _normalize_group_size as owner

    assert consumer is owner
    assert owner(-1, 128) == 128
    assert owner(32, 128) == 32

    for group_size, in_features in ((-2, 128), (0, 128), (3, 128), (32, 100)):
        with pytest.raises(ValueError) as error:
            owner(group_size, in_features)
        # The two copies disagreed on the message prefix; consolidation
        # normalizes both to the owner's "Paro:" prefix.
        assert str(error.value).startswith("Paro:")


def test_torch_shift_helpers_single_owner():
    from gptqmodel.nn_modules import exllamav3_torch
    from gptqmodel.nn_modules.qlinear import _torch_left_shift, _torch_right_shift, gguf
    from gptqmodel.utils import torch as owner

    assert _torch_right_shift is owner._torch_right_shift
    assert _torch_left_shift is owner._torch_left_shift
    assert exllamav3_torch._torch_right_shift is owner._torch_right_shift
    assert exllamav3_torch._torch_left_shift is owner._torch_left_shift
    assert gguf._torch_right_shift is owner._torch_right_shift
    assert gguf._torch_left_shift is owner._torch_left_shift

    for shifts in (0, 1, 7, 31):
        assert owner._torch_shift_factor(shifts, torch.device("cpu")) == 1 << shifts

    tensor_shifts = torch.tensor([0, 1, 7], dtype=torch.int32)
    expected = torch.pow(torch.full_like(tensor_shifts.to(torch.int64), 2), tensor_shifts.to(torch.int64))
    assert torch.equal(
        owner._torch_shift_factor(tensor_shifts, torch.device("cpu")),
        expected,
    )

    values = torch.tensor([-8, -1, 0, 1, 8], dtype=torch.int32)
    for shifts in (0, 1, 2):
        assert torch.equal(
            owner._torch_right_shift(values, shifts),
            torch.bitwise_right_shift(values, shifts),
        )
        assert torch.equal(
            owner._torch_left_shift(values, shifts),
            torch.bitwise_left_shift(values, shifts),
        )


def test_get_same_device_cm_single_owner():
    from gptqmodel.quantization.awq.modules.triton import gemm as awq_gemm
    from gptqmodel.quantization.paro.modules.triton import gemm as paro_gemm
    from gptqmodel.utils.triton_device import get_same_device_cm as owner

    assert awq_gemm.get_same_device_cm is owner
    assert paro_gemm.get_same_device_cm is owner

    class Tensor:
        device = type("Device", (), {"type": "cuda", "index": 3})()

    context = owner(Tensor())
    assert isinstance(context, torch.cuda.device)
    assert context.idx == 3


def test_mlx_runtime_helpers_single_owner():
    mx = pytest.importorskip("mlx.core")

    from gptqmodel.nn_modules.qlinear import bitsandbytes, gguf
    from gptqmodel.quantization import mlx_exl3_block_ldl, mlx_exl3_hessian
    from gptqmodel.utils import sealkv_mlx_cache, turboquant_mlx
    from gptqmodel.utils.mlx_runtime import all_finite, mlx_quantization_available, model_dtype

    assert turboquant_mlx._model_dtype is model_dtype
    assert sealkv_mlx_cache._model_dtype is model_dtype
    assert mlx_exl3_hessian._all_finite is all_finite
    assert mlx_exl3_block_ldl._all_finite is all_finite
    assert gguf._mlx_quantization_available is mlx_quantization_available
    assert bitsandbytes._mlx_quantization_available is mlx_quantization_available
    assert isinstance(mlx_quantization_available(), bool)

    class Model:
        def __init__(self, parameters):
            self._parameters = parameters

        def parameters(self):
            return self._parameters

    assert model_dtype(Model({"w": mx.zeros((2,), dtype=mx.bfloat16)})) == mx.bfloat16
    assert model_dtype(Model({})) == mx.float16
    assert model_dtype(object()) == mx.float16

    assert all_finite(mx.array([1.0, 2.0]), stream=mx.cpu)
    assert not all_finite(mx.array([1.0, float("inf")]), stream=mx.cpu)


def test_to_mx_single_owner():
    mx = pytest.importorskip("mlx.core")

    from gptqmodel.nn_modules.qlinear import bitsandbytes
    from gptqmodel.quantization import foem, mlx_exl3_pipeline, qqq, rtn
    from gptqmodel.utils.mlx_runtime import to_mx

    for module in (rtn, qqq, foem, mlx_exl3_pipeline, bitsandbytes):
        assert module._to_mx is to_mx

    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    array = to_mx(tensor)
    assert array.shape == (2, 3)
    assert array.dtype == mx.float32


def test_normalize_eos_token_ids_single_owner():
    from gptqmodel.utils import sglang, vllm
    from gptqmodel.utils.generation import normalize_eos_token_ids as owner

    assert vllm._normalize_eos_token_ids is owner
    assert sglang._normalize_eos_token_ids is owner

    assert owner(3) == [3]
    assert owner([1, 2]) == [1, 2]
    assert owner((1, 2)) == [1, 2]
    assert owner(torch.tensor(3)) == [3]
    assert owner(torch.tensor([1, 2])) == [1, 2]

    for value in (True, 1.5, "1", None, [1, True]):
        with pytest.raises(TypeError, match="`eos_token_id`"):
            owner(value)


def test_weight_to_matrix_single_owner():
    from gptqmodel.models.ports.runtime import Conv1D
    from gptqmodel.nn_modules.qlinear import bitsandbytes, fp8, gguf
    from gptqmodel.utils.tensor import _weight_to_matrix as owner

    assert fp8._weight_to_matrix is owner
    assert bitsandbytes._weight_to_matrix is owner

    linear = nn.Linear(4, 3, bias=False)
    conv = nn.Conv1d(4, 3, 1)
    conv1d = Conv1D(4, 3)

    assert torch.equal(owner(linear), linear.weight.detach())
    assert torch.equal(owner(conv), conv.weight.detach().flatten(1))
    assert torch.equal(owner(conv1d), conv1d.weight.detach().T)
    assert torch.equal(gguf.GGUFTorchLinear._weight_to_matrix(object(), linear), linear.weight.detach())


def test_resolve_module_exec_device_single_owner():
    from gptqmodel.looper.awq_processor import _resolve_module_exec_device as looper
    from gptqmodel.quantization.awq.quantize.scale import _resolve_module_exec_device as scale
    from gptqmodel.utils.device import resolve_module_exec_device as owner

    assert looper is owner
    assert scale is owner

    linear = nn.Linear(2, 2)
    assert owner(linear) == linear.weight.device

    linear.target_device = "cuda:1"
    assert owner(linear) == torch.device("cuda:1")

    linear.target_device = "not-a-device"
    assert owner(linear) == linear.weight.device

    assert owner(nn.Module()) == torch.device("cpu")


def test_extract_logits_single_owner():
    from gptqmodel.quantization.ost.apply import _extract_logits as apply_owner
    from gptqmodel.quantization.ost.common import extract_logits as owner
    from gptqmodel.quantization.ost.train import _extract_logits as train_owner

    assert apply_owner is owner
    assert train_owner is owner

    logits = torch.zeros(2, 3)

    class Outputs:
        def __init__(self, value):
            self.logits = value

    assert owner(Outputs(logits)) is logits
    assert owner((logits,)) is logits
    assert owner([logits]) is logits

    for value in (object(), {"logits": logits}, None, 5):
        with pytest.raises(TypeError, match="did not return logits"):
            owner(value)


def test_native_support_single_owner():
    from gptqmodel.utils import cptc, fitq
    from gptqmodel.utils.native_support import host_supported, native_supported

    assert fitq.native_supported is native_supported
    assert cptc.native_supported is native_supported
    assert fitq.host_supported is host_supported
    assert cptc.host_supported is host_supported

    assert native_supported(torch.device("cpu")) is False
    assert host_supported() == any(
        native_supported(torch.device("cuda", index))
        for index in range(torch.cuda.device_count())
    )


def test_next_multiple_single_owner():
    from gptqmodel.nn_modules.qlinear.exllamav2_awq import next_multiple as consumer
    from gptqmodel.utils.exllamav2 import next_multiple as owner

    assert consumer is owner
    for value, multiple in ((0, 128), (1, 128), (127, 128), (128, 128), (129, 128), (-1, 128)):
        assert owner(value, multiple) == ((value + multiple - 1) // multiple) * multiple
    with pytest.raises(ZeroDivisionError):
        owner(1, 0)


def test_dtype_name_single_owner():
    from gptqmodel.looper.checkpoint_tensor_schema import _dtype_name as schema
    from gptqmodel.utils.dtype_names import dtype_name as owner
    from gptqmodel.utils.kv_cache import _dtype_name as kv_cache
    from gptqmodel.weight_loader.store import _dtype_name as store

    assert store is owner
    assert kv_cache is owner
    assert schema is owner

    dtypes = [
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int8,
        torch.uint8,
        torch.int32,
        torch.int64,
        torch.bool,
        torch.float64,
        torch.complex64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e8m0fnu,
    ]
    for dtype in dtypes:
        assert owner(dtype) == str(dtype).split(".", 1)[1]
