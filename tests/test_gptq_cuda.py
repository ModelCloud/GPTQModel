import pytest
import torch

from gptqmodel.quantization import gptq as gptq_module
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ, _dynamic_group_processing_blocks
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize(
    "ordering,symmetric,columns,group_size,static_groups,actual_hessian",
    [
        ("group_aware", True, 256, 128, False, False),
        ("act_order", True, 256, 128, False, False),
        ("none", False, 256, 128, False, False),
        ("group_aware", True, 192, 128, False, False),
        ("group_aware", True, 256, 128, False, True),
        ("none", True, 256, 16, False, False),
        ("group_aware", False, 256, 32, False, True),
        ("none", True, 256, 64, False, False),
        ("none", True, 256, 256, False, True),
        ("none", True, 256, 512, False, False),
        ("none", True, 256, 1024, False, False),
        ("none", True, 256, -1, False, False),
        ("act_order", True, 256, 32, True, False),
        ("group_aware", False, 256, 32, True, False),
        ("none", False, 256, 64, True, False),
        ("none", True, 256, 48, False, False),
        ("none", True, 256, 1, False, False),
        ("none", False, 256, 7, False, False),
        ("none", True, 256, 129, False, False),
        ("none", True, 192, 48, False, False),
    ],
)
def test_fused_gptq_matches_eager_exactly(
    monkeypatch, bits, ordering, symmetric, columns, group_size, static_groups, actual_hessian,
):
    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    device = torch.device("cuda:0")
    torch.manual_seed(117)
    weight = torch.randn(13, columns, device=device)
    inputs = torch.randn(1, 192, columns, device=device)
    if ordering == "group_aware" and static_groups:
        inputs[..., :group_size] *= 0.25
        inputs[..., group_size : 2 * group_size] *= 4
    factor = torch.triu(torch.randn(columns, columns, device=device) * 0.001)
    factor.diagonal().fill_(1.0)

    def quantize(disable_fusion):
        configure_kernel(KernelConfig(gptq_fused_block_update=not disable_fusion))

        layer = torch.nn.Linear(columns, 13, bias=False, device=device)
        layer.weight.data.copy_(weight)
        qcfg = QuantizeConfig(
            bits=bits,
            group_size=group_size,
            sym=symmetric,
            desc_act=ordering == "act_order",
            act_group_aware=ordering == "group_aware",
            static_groups=static_groups,
            mse=2.0 if bits == 2 and not symmetric and group_size == 128 else 0.0,
        )
        task = GPTQ(layer, qcfg=qcfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(inputs, None)
        if not actual_hessian:
            task.hessian_inverse = lambda _h: (factor, qcfg.damp_percent)
        return task.quantize(blocksize=128)

    original = gptq_cuda.gptq_block_update
    launches = []

    def counted(*args, **kwargs):
        launches.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(gptq_cuda, "gptq_block_update", counted)
    eager = quantize(disable_fusion=True)
    fused = quantize(disable_fusion=False)
    torch.cuda.synchronize(device)

    processing_group_size = -1 if static_groups else group_size
    expected_launches = sum(
        stop - start == 128
        for start, stop in _dynamic_group_processing_blocks(
            columns, 128, processing_group_size
        )
    )
    assert len(launches) == expected_launches
    for index in (0, 1, 2, 3):
        torch.testing.assert_close(fused[index], eager[index], rtol=0, atol=0)
    assert fused[5] == eager[5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_falls_back_when_cuda_extension_is_unavailable(monkeypatch):
    from gptqmodel.quantization import gptq_cuda

    configure_kernel(KernelConfig(gptq_fused_block_update=True))
    monkeypatch.setattr(gptq_cuda, "block_update_available", lambda: False)

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("CUDA block update should not run without the extension")

    monkeypatch.setattr(gptq_cuda, "gptq_block_update", should_not_run)
    torch.manual_seed(119)
    layer = torch.nn.Linear(128, 8, bias=False, device="cuda")
    cfg = QuantizeConfig(bits=4, group_size=128, act_group_aware=True)
    task = GPTQ(layer, qcfg=cfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(torch.randn(1, 192, 128, device="cuda"), None)
    result = task.quantize(blocksize=128)
    assert result[0].shape == layer.weight.shape


def test_cpu_quantization_keeps_python_block_loop(monkeypatch):
    from gptqmodel.quantization import gptq_cuda

    def should_not_load():
        raise AssertionError("CPU quantization must not load the CUDA extension")

    monkeypatch.setattr(gptq_cuda, "block_update_available", should_not_load)
    torch.manual_seed(121)
    layer = torch.nn.Linear(128, 8, bias=False)
    cfg = QuantizeConfig(bits=4, group_size=128, act_group_aware=True)
    task = GPTQ(layer, qcfg=cfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(torch.randn(1, 192, 128), None)
    result = task.quantize(blocksize=128)
    assert result[0].shape == layer.weight.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
def test_cuda_block_rounding_ties_and_saturation_match_eager(bits):
    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    values = torch.tensor(
        [-100.0, -2.125, -0.625, -0.375, -0.125, 0.125, 0.375, 0.625, 2.125, 100.0],
        device="cuda", dtype=torch.float32,
    )
    work = values.repeat(13)[:128].unsqueeze(0).repeat(3, 1)
    hinv = torch.eye(128, device="cuda")
    scale = torch.full((1, 3), 0.25, device="cuda")
    maxq = (1 << bits) - 1
    zero = torch.tensor([[float(1 << (bits - 1)), float(maxq - 1), 1.0]], device="cuda")
    column_group = torch.zeros(128, device="cuda", dtype=torch.int32)

    eager_work = work.clone()
    eager_q = torch.empty_like(work)
    eager_error = torch.empty_like(work)
    eager_loss = torch.empty_like(work)
    for column in range(128):
        w = eager_work[:, column]
        q = scale.flatten() * (
            torch.clamp(torch.round(w / scale.flatten()) + zero.flatten(), 0, maxq)
            - zero.flatten()
        )
        eager_q[:, column] = q
        delta = eager_error[:, column]
        torch.sub(w, q, out=delta)
        eager_loss[:, column] = delta.square()
        eager_work[:, column:] -= delta.unsqueeze(1) * hinv[column, column:]

    cuda_work = work.clone()
    cuda_q = torch.empty_like(work)
    cuda_error = torch.empty_like(work)
    cuda_loss = torch.empty_like(work)
    gptq_cuda.gptq_block_update(
        cuda_work, hinv, scale, zero, column_group, None, None,
        cuda_q, cuda_error, cuda_loss, maxq,
    )
    for actual, expected in zip(
        (cuda_work, cuda_q, cuda_error, cuda_loss),
        (eager_work, eager_q, eager_error, eager_loss),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_block_preserves_nan_quantization():
    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    work = torch.ones(1, 128, device="cuda")
    work[0, 0] = float("nan")
    hinv = torch.eye(128, device="cuda")
    scale = torch.ones(1, 1, device="cuda")
    zero = torch.full((1, 1), 8.0, device="cuda")
    column_group = torch.zeros(128, device="cuda", dtype=torch.int32)
    q = torch.empty_like(work)
    errors = torch.empty_like(work)
    losses = torch.empty_like(work)
    gptq_cuda.gptq_block_update(
        work, hinv, scale, zero, column_group, None, None, q, errors, losses, 15
    )
    assert torch.isnan(q[0, 0])
    assert torch.isnan(errors[0, 0])
    assert torch.isnan(losses[0, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "lo_stride,hi_stride",
    [
        (4, 4),
        (4, 8),
        (8, 4),
        (8, 12),
        (12, 8),
    ],
)
def test_cuda_block_update_uses_each_code_bound_stride(lo_stride, hi_stride):
    """Padded code-bound views must be read with their own outer strides."""

    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    device = torch.device("cuda:0")
    rows, groups, maxq = 4, 2, 15
    code_lo = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]], device=device
    )
    code_hi = torch.tensor(
        [[7.0, 8.0, 9.0, 10.0], [9.0, 10.0, 11.0, 12.0]], device=device
    )
    capacity = (groups - 1) * max(lo_stride, hi_stride) + rows

    def padded_view(values, stride):
        # Backing storage covers both the real stride and the other bound's
        # stride so the pre-fix kernel reads the sentinel padding, not OOB.
        backing = torch.full((capacity,), 15.0, device=device)
        view = torch.as_strided(backing, values.shape, (stride, 1))
        view.copy_(values)
        return view

    lo_view = padded_view(code_lo, lo_stride)
    hi_view = padded_view(code_hi, hi_stride)
    assert lo_view.stride() == (lo_stride, 1)
    assert hi_view.stride() == (hi_stride, 1)

    work = torch.zeros((rows, 128), device=device)
    work[:, 0] = -100.0
    work[:, 1] = 100.0
    work[:, 64] = -100.0
    work[:, 65] = 100.0
    scale = torch.ones((groups, rows), device=device)
    zero = torch.zeros_like(scale)
    column_group = torch.arange(128, device=device, dtype=torch.int32) // 64
    quantized = torch.empty_like(work)
    errors = torch.empty_like(work)
    losses = torch.empty_like(work)

    gptq_cuda.gptq_block_update(
        work.clone(),
        torch.eye(128, device=device),
        scale,
        zero,
        column_group,
        lo_view,
        hi_view,
        quantized,
        errors,
        losses,
        maxq,
    )

    expected = work.clone()
    for group in range(groups):
        columns = slice(group * 64, (group + 1) * 64)
        expected[:, columns] = torch.clamp(
            work[:, columns],
            min=code_lo[group].unsqueeze(1),
            max=code_hi[group].unsqueeze(1),
        )
    torch.testing.assert_close(quantized, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("rows", [0, 2])
def test_cuda_block_empty_rows_is_noop(rows):
    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    device = torch.device("cuda:0")
    work = torch.ones(rows, 128, device=device)
    hinv = torch.eye(128, device=device)
    scale = torch.ones(2, rows, device=device)
    zero = torch.zeros(2, rows, device=device)
    column_group = torch.arange(128, device=device, dtype=torch.int32) // 64
    code_lo = torch.zeros_like(scale)
    code_hi = torch.full_like(scale, 15.0)
    quantized = torch.empty_like(work)
    errors = torch.empty_like(work)
    losses = torch.empty_like(work)

    gptq_cuda.gptq_block_update(
        work, hinv, scale, zero, column_group, code_lo, code_hi,
        quantized, errors, losses, 15,
    )
    torch.cuda.synchronize(device)
    assert work.shape == (rows, 128)
    assert quantized.shape == (rows, 128)
    if rows == 0:
        assert work.numel() == 0
    else:
        assert torch.isfinite(work).all()
        assert torch.isfinite(quantized).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_block_empty_rows_still_validates_arguments():
    from gptqmodel.quantization import gptq_cuda

    if not gptq_cuda.block_update_available():
        pytest.skip(gptq_cuda._EXTENSION.last_error_message())

    device = torch.device("cuda:0")
    empty = torch.empty(0, 128, device=device)
    hinv = torch.eye(128, device=device)
    scale = torch.ones(2, 0, device=device)
    zero = torch.zeros(2, 0, device=device)
    column_group = torch.arange(128, device=device, dtype=torch.int32) // 64
    outputs = [torch.empty_like(empty) for _ in range(3)]

    with pytest.raises(RuntimeError, match="code_lo and code_hi must be provided together"):
        gptq_cuda.gptq_block_update(
            empty, hinv, scale, zero, column_group, zero, None, *outputs, 15,
        )
    with pytest.raises(RuntimeError, match="hinv must be 128 by 128"):
        gptq_cuda.gptq_block_update(
            empty, torch.eye(64, device=device), scale, zero, column_group,
            None, None, *outputs, 15,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("ordering", ["desc_act", "act_group_aware"])
def test_hessian_permutation_oom_fallback_permutes_w_once(monkeypatch, ordering):
    """Injecting the H-gather OOM must not permute W a second time.

    The real failure mode is a CUDA OOM while gathering the Hessian into its
    ``cols x cols`` temporaries.  Raise the same ``RuntimeError`` at the
    package-owned symmetric gather instead of waiting for the allocator, then
    check that the fallback's W and H use one permutation.
    """
    device = torch.device("cuda:0")
    columns, rows, group_size = 64, 8, 16
    torch.manual_seed(20261116)
    weight = torch.randn(rows, columns)
    # Distinct column scales give a non-identity permutation in both modes.
    inputs = torch.randn(1, 128, columns) * torch.linspace(0.1, 4.0, columns)

    layer = torch.nn.Linear(columns, rows, bias=False, device=device)
    layer.weight.data.copy_(weight.to(device))
    qcfg = QuantizeConfig(
        bits=4,
        group_size=group_size,
        desc_act=ordering == "desc_act",
        act_group_aware=ordering == "act_group_aware",
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(inputs.to(device), None)
    task.finalize_hessian(device)

    original_gather = gptq_module.gather_symmetric_permutation
    original_find_params = task.quantizer.find_params
    original_hessian_inverse = task.hessian_inverse
    injected = {}
    fallback_w = []

    def gather(matrix, perm):
        if (
            not injected
            and matrix is task.H
            and matrix.device.type == "cuda"
        ):
            injected["perm"] = perm.detach().clone()
            injected["H"] = matrix.detach().clone()
            raise RuntimeError("CUDA out of memory")
        return original_gather(matrix, perm)

    def find_params(x, *args, **kwargs):
        if injected:
            fallback_w.append(x.detach().clone())
        return original_find_params(x, *args, **kwargs)

    def hessian_inverse(hessian):
        if injected and "H_permuted" not in injected:
            injected["H_permuted"] = hessian.detach().clone()
        return original_hessian_inverse(hessian)

    monkeypatch.setattr(gptq_module, "gather_symmetric_permutation", gather)
    monkeypatch.setattr(task.quantizer, "find_params", find_params)
    monkeypatch.setattr(task, "hessian_inverse", hessian_inverse)
    task.quantize()

    assert "perm" in injected, "the injected Hessian OOM was never reached"
    assert "H_permuted" in injected, "quantization never used the permuted Hessian"
    assert fallback_w, "the CPU fallback never refit the quantizer"
    perm = injected["perm"]
    assert not torch.equal(perm.cpu(), torch.arange(columns)), "test permutation must be non-identity"

    expected_h = injected["H"][perm][:, perm].cpu()
    expected_w = weight[:, perm.cpu()]
    torch.testing.assert_close(injected["H_permuted"].cpu(), expected_h, rtol=0, atol=0)
    torch.testing.assert_close(fallback_w[0].cpu(), expected_w, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("ordering", ["desc_act", "act_group_aware"])
def test_weight_scratch_oom_falls_back_after_hessian_permutation(
    monkeypatch, ordering,
):
    """A failure allocating W's scratch must still finish with the permuted H."""

    device = torch.device("cuda:0")
    columns, rows, group_size = 64, 8, 16
    torch.manual_seed(20261230)
    weight = torch.randn(rows, columns)
    inputs = torch.randn(1, 128, columns) * torch.linspace(0.1, 4.0, columns)

    layer = torch.nn.Linear(columns, rows, bias=False, device=device)
    layer.weight.data.copy_(weight.to(device))
    qcfg = QuantizeConfig(
        bits=4,
        group_size=group_size,
        desc_act=ordering == "desc_act",
        act_group_aware=ordering == "act_group_aware",
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(inputs.to(device), None)
    task.finalize_hessian(device)

    original_scratch = gptq_module._permutation_scratch
    original_gather = gptq_module.gather_symmetric_permutation
    original_find_params = task.quantizer.find_params
    captured = {}
    fallback_w = []

    def gather(matrix, perm):
        if "perm" not in captured and matrix is task.H:
            captured["perm"] = perm.detach().clone()
        return original_gather(matrix, perm)

    def scratch(tensor):
        if (
            "raised" not in captured
            and tuple(tensor.shape) == (rows, columns)
        ):
            captured["raised"] = True
            raise RuntimeError("CUDA out of memory")
        return original_scratch(tensor)

    def find_params(x, *args, **kwargs):
        if "raised" in captured and not fallback_w:
            fallback_w.append(x.detach().clone())
        return original_find_params(x, *args, **kwargs)

    monkeypatch.setattr(gptq_module, "_permutation_scratch", scratch)
    monkeypatch.setattr(gptq_module, "gather_symmetric_permutation", gather)
    monkeypatch.setattr(task.quantizer, "find_params", find_params)
    task.quantize()

    assert "raised" in captured, "the weight scratch allocation was never reached"
    assert "perm" in captured, "the Hessian permutation was never captured"
    assert fallback_w, "the CPU fallback never refit the quantizer"
    assert fallback_w[0].device.type == "cpu"
    expected_w = weight[:, captured["perm"].cpu()]
    torch.testing.assert_close(fallback_w[0], expected_w, rtol=0, atol=0)
