# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn as nn

from gptqmodel.utils.offload import _clone_into_buffer, _clone_into_parameter


def test_clone_helpers_detach_and_convert_into_fresh_storage():
    source = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    transposed = source.t()
    for value, dtype in ((source, torch.float32), (transposed, None)):
        parameter = _clone_into_parameter(value, device=torch.device("cpu"), dtype=dtype, requires_grad=True)
        buffer = _clone_into_buffer(value, device=torch.device("cpu"), dtype=dtype)
        expected = value.to(dtype=dtype)
        assert isinstance(parameter, nn.Parameter)
        assert parameter.requires_grad
        assert parameter.dtype == expected.dtype
        assert buffer.dtype == expected.dtype
        assert torch.equal(parameter.detach(), expected)
        assert torch.equal(buffer, expected)
        assert parameter.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
        assert buffer.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()


@pytest.mark.parametrize("helper", [_clone_into_parameter, _clone_into_buffer])
@pytest.mark.parametrize("target_dtype", [None, torch.float32])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_device_and_dtype_move_allocates_one_result(helper, target_dtype):
    device = torch.device("cuda")
    source = torch.randn(4096, 4096, dtype=torch.float16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    if helper is _clone_into_parameter:
        result = helper(source, device=device, dtype=target_dtype, requires_grad=False)
    else:
        result = helper(source, device=device, dtype=target_dtype)
    torch.cuda.synchronize()

    expected_dtype = source.dtype if target_dtype is None else target_dtype
    result_bytes = result.numel() * result.element_size()
    expected_bytes = 4096 * 4096 * torch.empty((), dtype=expected_dtype).element_size()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert result_bytes == expected_bytes
    assert peak_delta <= result_bytes * 1.25, (
        f"{helper.__name__} peaked at {peak_delta / 2**20:.1f} MiB for a "
        f"{result_bytes / 2**20:.1f} MiB result"
    )
    assert result.device.type == "cuda"
    assert result.device.index == torch.cuda.current_device()
    assert result.dtype == expected_dtype
    torch.testing.assert_close(result.detach().cpu(), source.to(expected_dtype))
