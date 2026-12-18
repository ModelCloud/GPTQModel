import pytest
import torch
from parameterized import parameterized
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.quantization.config import FORMAT, METHOD, CalibrationConfig, QuantizeConfig


_GRID_DEVICES = ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)]


def _scale_clip_bound(bound: torch.Tensor, factor: float) -> torch.Tensor:
    """Shrink a clip bound with one FP32 multiply and one final rounding.

    Multiplying a half-precision tensor by a Python scalar is backend-defined:
    HIP rounds the scalar into the tensor dtype before multiplying, while CUDA
    and CPU keep the product in FP32. The production clip grid multiplies by
    an FP32 factor tensor and rounds the result once, so make the oracle's
    rounding order explicit and device-independent.
    """
    compute_dtype = (
        torch.float32
        if bound.dtype in (torch.float16, torch.bfloat16)
        else bound.dtype
    )
    return (bound.to(compute_dtype) * factor).to(bound.dtype)


def _sequential_clip_grid(qcfg, w, input_feat, n_grid=20, max_shrink=0.5):
    """Independent scalar-grid oracle, including low-precision arithmetic.

    The clipped candidate and its quantization stay in the checkpoint dtype,
    but the reconstruction score is accumulated in float32 for a half
    precision checkpoint (#5752). FP16/BF16 round several distinct positive
    losses to the same value, so the strict-improvement test would otherwise
    keep an arbitrarily early grid step instead of the minimum.
    """
    group_size = qcfg.group_size if qcfg.group_size > 0 else w.shape[1]
    score_dtype = (
        torch.float32 if w.dtype in (torch.float16, torch.bfloat16) else w.dtype
    )
    x = input_feat.reshape(1, -1, w.shape[1] // group_size, group_size)
    w = w.reshape(w.shape[0], 1, -1, group_size)
    x_score = x.to(score_dtype)
    original_bound = w.abs().amax(dim=-1, keepdim=True)
    best_bound = original_bound.clone()
    best_error = torch.full(
        original_bound.shape, float("inf"), dtype=score_dtype, device=w.device
    )
    original_output = (x_score * w.to(score_dtype)).sum(-1)
    for step in range(int(n_grid * max_shrink)):
        bound = _scale_clip_bound(original_bound, 1 - step / n_grid)
        clipped = torch.clamp(w, -bound, bound)
        wide = torch.float64
        if qcfg.sym:
            scale = clipped.abs().amax(-1, keepdim=True).clamp(min=1e-5)
            scale = scale / (2 ** (qcfg.bits - 1) - 1)
            quantized = torch.round(clipped.to(wide) / scale.to(wide)).clamp(
                -(2 ** (qcfg.bits - 1)), 2 ** (qcfg.bits - 1) - 1,
            ).to(w.dtype) * scale
        else:
            low = clipped.amin(-1, keepdim=True).clamp_max(0)
            high = clipped.amax(-1, keepdim=True).clamp_min(0)
            maxq = 2 ** qcfg.bits - 1
            scale = ((high.to(wide) - low.to(wide)).clamp(min=1e-5) / maxq).to(w.dtype)
            zero = (-torch.round(low.to(wide) / scale.to(wide))).clamp(0, maxq).to(w.dtype)
            codes = (torch.round(clipped.to(wide) / scale.to(wide)) + zero).clamp(0, maxq)
            quantized = (codes.to(w.dtype) - zero) * scale
        output = (x_score * quantized).sum(-1)
        error = (output - original_output).pow(2).mean(1).reshape_as(best_error)
        better = error < best_error
        best_bound = torch.where(better, bound, best_bound)
        best_error = torch.where(better, error, best_error)
    return best_bound.squeeze(1)


@pytest.mark.parametrize("device", _GRID_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("group_size", [-1, 32])
@pytest.mark.parametrize("budget", [0, 1])
def test_clip_grid_low_precision_oracle(device, dtype, sym, group_size, budget):
    g = torch.Generator().manual_seed(42)
    w = torch.randn(64, 128, generator=g).to(device=device, dtype=dtype)
    x = torch.randn(19, 128, generator=g).to(device=device, dtype=dtype)
    qcfg = QuantizeConfig(
        quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=group_size, sym=sym,
        mse={"clip_grid_budget": budget},
    )
    processor = _ClipTestAWQProcessor(qcfg)
    expected = _sequential_clip_grid(qcfg, w, x)
    actual = processor._compute_best_clip(w, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _GRID_DEVICES)
@pytest.mark.parametrize(
    "kind", ["empty_grid", "ties", "overflow", "nonfinite", "mixed_dtype"]
)
def test_clip_grid_edge_cases(device, kind):
    g = torch.Generator().manual_seed(42)
    w = torch.randn(128, 64, generator=g).to(device=device, dtype=torch.float16)
    x = torch.randn(7, 64, generator=g).to(device=device, dtype=torch.float16)
    shrink = 0.0 if kind == "empty_grid" else 0.5
    if kind == "ties":
        x.zero_()
    elif kind == "overflow":
        # A large but finite activation must not overflow the score. It used to
        # saturate the FP16 products, so the whole grid scored `inf` and the
        # unclipped bound was retained (#5752).
        x.mul_(1e4)
    elif kind == "nonfinite":
        # The all-non-finite grid still retains `org_max_val`. Keep the guard
        # reachable now that the score is float32: an explicit `inf` token
        # survives the cast, whereas the old FP16 overflow does not. Every
        # group must be poisoned, because the per-group error averages over
        # tokens before it is compared.
        x[0, :] = float("inf")
    elif kind == "mixed_dtype":
        x = x.float()
    qcfg = QuantizeConfig(
        quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=32,
        mse={"clip_grid_budget": 0},
    )
    processor = _ClipTestAWQProcessor(qcfg)
    expected = _sequential_clip_grid(qcfg, w, x, max_shrink=shrink)
    actual = processor._compute_best_clip(w, x, max_shrink=shrink)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("out_features", [96, 100, 130])
@pytest.mark.parametrize("group_size", [-1, 32])
def test_clip_search_handles_a_partial_output_tile(out_features, group_size):
    """#4474: clip search owns a tile size, not a second shape predicate.

    The portable AWQ packer only requires ``out_features`` divisible by its own
    packing factor, but clip search asserted divisibility by 64/256 and aborted
    a supported ``quantize()`` with a bare ``AssertionError``. The final tile is
    now partial, and each output row must still get its own bound.
    """

    g = torch.Generator().manual_seed(4474 + out_features)
    w = torch.randn(out_features, 128, generator=g)
    x = torch.randn(17, 128, generator=g)
    qcfg = QuantizeConfig(
        quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=group_size,
        mse={"clip_grid_budget": 0},
    )
    processor = _ClipTestAWQProcessor(qcfg)

    actual = processor._compute_best_clip(w, x)

    assert actual.shape[0] == out_features
    assert torch.isfinite(actual).all()
    assert (actual > 0).all()

    # Clip search is row-independent, so each tile must reproduce the same
    # single-tile search over its own rows. A missing tail would leave zeros.
    head = processor._compute_best_clip(w[:64], x)
    torch.testing.assert_close(actual[:64], head, rtol=0, atol=0)
    tail = processor._compute_best_clip(w[64:], x)
    torch.testing.assert_close(actual[64:], tail, rtol=0, atol=0)


@pytest.mark.parametrize("out_features", [1, 7, 63, 65])
def test_clip_search_covers_every_row_for_awkward_widths(out_features):
    """Widths below, at, and just above the tile size all get a bound per row."""

    g = torch.Generator().manual_seed(out_features)
    w = torch.randn(out_features, 64, generator=g)
    x = torch.randn(11, 64, generator=g)
    qcfg = QuantizeConfig(
        quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=32,
        mse={"clip_grid_budget": 0},
    )
    processor = _ClipTestAWQProcessor(qcfg)

    actual = processor._compute_best_clip(w, x)

    assert actual.shape[0] == out_features
    torch.testing.assert_close(
        actual, _sequential_clip_grid(qcfg, w, x), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_asymmetric_clip_uses_one_range_read_for_safe_candidate_chunks():
    device = "cuda"
    config = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=32,
                            sym=False, mse={"clip_grid_budget": 0})
    processor = _ClipTestAWQProcessor(config)
    generator = torch.Generator(device=device).manual_seed(8)
    weight = torch.randn(8, 64, device=device, dtype=torch.float16, generator=generator)
    rows = torch.randn(11, 64, device=device, dtype=torch.float16, generator=generator)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = processor._compute_best_clip(weight, rows)
    reads = sum(event.count for event in profile.key_averages() if event.key == "aten::_local_scalar_dense")
    torch.testing.assert_close(actual, _sequential_clip_grid(config, weight, rows), rtol=0, atol=0)
    assert reads <= 1


def test_clip_grid_slices_reference_product():
    """The unclipped reference must obey the same token tiling as candidates."""
    products = []

    class TrackProducts(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.out) and output.ndim >= 4:
                products.append(output.numel())
            return output

    qcfg = QuantizeConfig(
        quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=32,
        mse={"clip_grid_budget": 0},
    )
    processor = _ClipTestAWQProcessor(qcfg)
    w = torch.ones(64, 128)
    x = torch.ones(19, 128)
    with TrackProducts():
        processor._compute_best_clip(w, x)
    assert products
    assert max(products) <= w.numel()


class _ClipTestAWQProcessor(AWQProcessor):
    def __init__(self, qcfg: QuantizeConfig) -> None:
        super().__init__(
            tokenizer=None,
            qcfg=qcfg,
            calibration=CalibrationConfig(),
            gptq_model=None,
            model=None,
            calculate_w_wq_diff=False,
        )

    def _module_forward(self, x, module, module_kwargs):
        return module(x)


def _legacy_clip(processor: AWQProcessor, w: torch.Tensor, input_feat: torch.Tensor):
    group_size = processor.qcfg.group_size if processor.qcfg.group_size > 0 else w.shape[1]
    input_feat = input_feat.view(-1, input_feat.shape[-1])
    input_feat = input_feat.reshape(1, input_feat.shape[0], -1, group_size)
    step_size = max(1, input_feat.shape[1] // 512)
    input_feat = input_feat[:, ::step_size]

    w = w.reshape(w.shape[0], 1, -1, group_size)
    score_dtype = (
        torch.float32 if w.dtype in (torch.float16, torch.bfloat16) else w.dtype
    )
    input_feat = input_feat.to(score_dtype)
    oc_batch_size = 256 if w.shape[0] % 256 == 0 else 64
    assert w.shape[0] % oc_batch_size == 0
    best_max_val_all = []
    for i_b in range(w.shape[0] // oc_batch_size):
        w_chunk = w[i_b * oc_batch_size: (i_b + 1) * oc_batch_size]
        org_max_val = w_chunk.abs().amax(dim=-1, keepdim=True)
        best_max_val = org_max_val.clone()
        min_errs = torch.full(
            org_max_val.shape, float("inf"), dtype=score_dtype, device=w_chunk.device
        )
        input_feat = input_feat.to(w_chunk.device)
        org_out = (input_feat * w_chunk).sum(dim=-1)
        for i_s in range(int(0.5 * 20)):
            max_val = _scale_clip_bound(org_max_val, 1 - i_s / 20)
            min_val = -max_val
            cur_w = torch.clamp(w_chunk, min_val, max_val)
            q_w = processor.pseudo_quantize_tensor(cur_w)[0]
            cur_out = (input_feat * q_w).sum(dim=-1)
            err = (cur_out - org_out).pow(2).mean(dim=1).view(min_errs.shape)
            cur_best_idx = err < min_errs
            min_errs[cur_best_idx] = err[cur_best_idx]
            best_max_val[cur_best_idx] = max_val[cur_best_idx]
        best_max_val_all.append(best_max_val)
    return torch.cat(best_max_val_all, dim=0).squeeze(1)


@parameterized.expand([
    ("cpu", "cpu"),
    ("cuda", "cuda:0"),
])
def test_awq_clip_consistency(device_name: str, device_str: str):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for clip consistency test")

    dtype = torch.float32 if device_name == "cpu" else torch.float16
    processor = _ClipTestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))

    out_features = 256
    in_features = 3584
    w = torch.randn(out_features, in_features, dtype=dtype, device=device_str)
    tokens = 1024
    input_feat = torch.randn(tokens, in_features, dtype=dtype, device=device_str)

    # Compare the streaming implementation against the legacy tensor-per-iter path
    expected = _legacy_clip(processor, w.clone(), input_feat.clone())
    actual = processor._compute_best_clip(w, input_feat)

    tol = 1e-6 if dtype == torch.float32 else 1e-4
    assert torch.allclose(actual.cpu(), expected.cpu(), atol=tol, rtol=tol), \
        f"Inconsistent clip: max diff {(actual - expected).abs().max().item():.3e}"


@parameterized.expand([
    ("cpu", "cpu"),
    ("cuda", "cuda:0"),
])
def test_awq_clip_bound_fast_path_matches_derived(device_name: str, device_str: str):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available for the clip bound fast path test")

    dtype = torch.float32 if device_name == "cpu" else torch.float16
    processor = _ClipTestAWQProcessor(QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=128))

    torch.manual_seed(0)
    w = torch.randn(256, 512, dtype=dtype, device=device_str).reshape(-1, 128)
    bound = w.abs().amax(dim=1, keepdim=True)

    # `_compute_best_clip` clamps the block itself and then hands the quantizer the
    # bound it already knows, instead of letting it re-derive `abs().amax()`. The
    # supplied bound must reproduce the derived one exactly, for every clip ratio.
    for shrink in (1.0, 0.5, 0.25):
        limit = bound * shrink
        src = w.clamp(-limit, limit)
        derived = torch.empty_like(src)
        processor._pseudo_quantize_tensor_into(src.clone(), derived)
        provided = torch.empty_like(src)
        processor._pseudo_quantize_tensor_into(src.clone(), provided, abs_max=limit)
        assert torch.equal(derived.cpu(), provided.cpu()), (
            f"Bound fast path diverged at shrink {shrink}: "
            f"max diff {(derived - provided).abs().max().item():.3e}"
        )


@pytest.mark.parametrize("device", _GRID_DEVICES)
def test_clip_token_budget_selects_rows_across_the_capture(device):
    weight = torch.tensor([[1.0, 0.27]], device=device)
    features = torch.zeros(9, 2, device=device)
    features[:, 1] = 1
    features[5] = torch.tensor([100.0, 0.0], device=device)
    config = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=-1, sym=True)
    processor = _ClipTestAWQProcessor(config)

    # With four rows across nine tokens the selected positions are 0, 2, 5, 8.
    # Moving the large first-channel value between a selected and an omitted
    # row changes the loss only when the selection honors the requested cap.
    moved = features.clone()
    moved[4], moved[5] = features[5], features[4]
    expected = _sequential_clip_grid(config, weight, features[[0, 2, 5, 8]])
    expected_moved = _sequential_clip_grid(config, weight, moved[[0, 2, 5, 8]])
    assert not torch.equal(expected, expected_moved)
    torch.testing.assert_close(processor._compute_best_clip(weight, features, n_sample_token=4),
                               expected, rtol=0, atol=0)
    torch.testing.assert_close(processor._compute_best_clip(weight, moved, n_sample_token=4),
                               expected_moved, rtol=0, atol=0)


@pytest.mark.parametrize("device", _GRID_DEVICES)
@pytest.mark.parametrize("magnitude, weight_scale", [(1.0, 1.0), (2.0**80, 1.0), (2.0**80, 2.0**80)])
def test_bfloat16_clip_grid_scores_finite_wide_residuals(device, magnitude, weight_scale):
    weight = torch.tensor([[1.0, 0.27]], dtype=torch.bfloat16, device=device) * weight_scale
    rows = torch.tensor([[0.0, magnitude]], dtype=torch.bfloat16, device=device)
    config = QuantizeConfig(quant_method=METHOD.AWQ, format=FORMAT.GEMM, group_size=-1, sym=True)
    processor = _ClipTestAWQProcessor(config)
    reference = rows.double() @ weight.double().T

    scores = []
    for index in range(10):
        bound = torch.tensor((1 - index / 20) * weight_scale, dtype=torch.bfloat16, device=device)
        scale = bound / 7
        code = (weight.clamp(-bound, bound).double() / scale.double()).round().clamp(-7, 7)
        decoded = (code * scale.double()).to(weight.dtype).double()
        loss = (rows.double() @ decoded.T - reference).square().item()
        scores.append((loss, bound.item()))

    expected_loss, expected_bound = min(scores)
    assert expected_bound == 0.94921875 * weight_scale
    assert expected_loss < scores[0][0]
    assert processor._compute_best_clip(weight, rows).item() == expected_bound
