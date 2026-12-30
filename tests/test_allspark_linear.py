# SPDX-FileCopyrightText: 2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AllSparkLinear: GPTQ 8-bit layout -> repack -> GEMM.

Runs on both device paths of the ``allspark`` backend: CUDA (Ampere+) and
ROCm RDNA4 (gfx1200/gfx1201, WMMA port). The module must pick the matching
repack/kernel pair from the runtime device, so this is also the guard against
silently pairing a CUDA-packed weight with the HIP kernel.
"""

import pytest
import torch

from gptqmodel.utils.rocm import IS_ROCM
from gptqmodel.weight_loader import Placement


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AllSpark needs a CUDA device"
)


def _pack_gptq_8bit(weight: torch.Tensor):
    """Pack a (K, N) fp16 weight the way a GPTQ 8-bit checkpoint stores it."""
    k, n = weight.shape
    scale = (weight.abs().amax(dim=0) / 127).clamp_min(1e-8)
    codes = (weight / scale).round().add(128).clamp(0, 255).to(torch.int32)
    shifts = (torch.arange(4, device=weight.device, dtype=torch.int32) * 8).view(1, 4, 1)
    qweight = (codes.view(k // 4, 4, n) << shifts).sum(dim=1).to(torch.int32)
    return qweight.contiguous(), scale.view(1, n).to(weight.dtype), codes


def _kernel_supported() -> bool:
    if IS_ROCM:
        from gptqmodel.utils.allspark_hip import allspark_hip_supported

        return allspark_hip_supported()
    from gptqmodel.utils.allspark import allspark_supported

    return allspark_supported()


def _prewarm() -> bool:
    if IS_ROCM:
        from gptqmodel.utils.allspark_hip import prewarm_allspark_hip_extension

        return prewarm_allspark_hip_extension()
    from gptqmodel.utils.allspark import prewarm_allspark_extension

    return prewarm_allspark_extension()


def test_gptq_load_only_packing_contract():
    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear
    from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear
    from gptqmodel.utils.importer import _supports_pack_api

    assert not _supports_pack_api(AllSparkLinear)
    assert _supports_pack_api(AllSparkAwqLinear)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 16, 64])
def test_allspark_linear_matches_dequant(m, dtype):
    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    if not _kernel_supported():
        pytest.skip(
            "AllSpark requires compute capability >= 8.0 (CUDA) or gfx1200/gfx1201 (ROCm)"
        )
    assert _prewarm()

    k, n = 256, 512
    torch.manual_seed(42 + m)
    # Random, non-zero weights: a zero weight would let the hardware skip work
    # and would hide both repack bugs and dequant bugs.
    weight = torch.randn(k, n, dtype=torch.float32, device="cuda")
    weight = (weight * 0.02).to(dtype)
    qweight, scales, codes = _pack_gptq_8bit(weight)

    mod = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=False, dtype=dtype,
    ).cuda().to(dtype)
    mod.qweight.data.copy_(qweight)
    mod.scales.data.copy_(scales)
    mod.post_init()

    x = (torch.randn(m, k, dtype=torch.float32, device="cuda") * 0.02).to(dtype)
    out = mod(x)
    assert out.dtype == dtype
    # Reference in fp64 from the original codes: no reuse of kernel state.
    ref = x.double() @ ((codes.double() - 128) * scales.double()).to(dtype).double()

    rel = (out.double() - ref).abs().mean() / ref.abs().mean()
    assert torch.isfinite(out).all()
    assert rel < 2e-3, f"m={m} relative error {rel.item():.5f}"


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_biased_prefill_past_int32_workspace_boundary(dtype):
    """A biased prefill must not size its fused workspace in 32-bit.

    ``grid_x * Mtile * grid_y * Ntile`` is the padded M*N element count. Once
    rows x out_features exceeds 2^31 it wrapped int32, sign-extended to a huge
    ``size_t`` and ``torch::empty`` raised a negative dimension. With a single
    K slice the fused reduction never runs, so the padded FP32 C_tmp buffer
    must not be materialized at all.
    """
    if IS_ROCM or not _kernel_supported():
        pytest.skip("AllSpark CUDA (Ampere+) GPU required")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if properties.total_memory < 8 * 1024**3:
        pytest.skip("the int32 boundary regression needs at least 8 GiB of device memory")
    assert _prewarm()

    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    m, k, n = 131072, 256, 16448
    assert m * n > 2**31
    torch.manual_seed(5092)
    weight = (torch.randn(k, n, dtype=torch.float32, device="cuda") * 0.02).to(dtype)
    qweight, scales, codes = _pack_gptq_8bit(weight)
    bias = torch.randn(n, dtype=torch.float32, device="cuda") * 2.0

    mod = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=True, dtype=dtype,
    ).cuda().to(dtype)
    mod.qweight.data.copy_(qweight)
    mod.scales.data.copy_(scales)
    mod.bias.data.copy_(bias)
    mod.post_init()

    x = (torch.randn(m, k, dtype=torch.float32, device="cuda") * 0.02).to(dtype)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = mod(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert out.shape == (m, n)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    # The padded M*N FP32 workspace is ~8.6 GiB; the output alone is ~4.3 GiB.
    # Anything close to the sum means the unused C_tmp buffer was allocated.
    assert peak < 6 * 1024**3, f"unexpected transient workspace: {peak / 2**30:.2f} GiB"

    dense = ((codes.double() - 128.0) * scales.double()).to(dtype).double()
    for row in (0, 1, m // 2, m - 1):
        ref = x[row].double() @ dense + bias.double()
        rounded = ref.to(dtype)
        ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double()
               - rounded.double()).abs()
        excess = ((out[row].double() - ref).abs() - ulp).clamp_min(0)
        assert torch.all(excess <= 2e-3 + 2e-3 * ref.abs()), float(excess.max())


@pytest.mark.cuda
def test_biased_splitk_prefill_past_int32_workspace_boundary():
    """A huge biased prefill must not materialize a multi-GiB split-K buffer.

    The tile grid already covers thousands of SM waves, so split-K is skipped
    and the fused C_tmp workspace stays zero bytes. Before the grid-aware
    selector, this shape allocated an 8 GiB C_tmp partial buffer just to
    address it with 64-bit offsets.
    """
    if IS_ROCM or not _kernel_supported():
        pytest.skip("AllSpark CUDA (Ampere+) GPU required")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if properties.total_memory < 20 * 1024**3:
        pytest.skip("the split-K boundary regression needs at least 20 GiB of device memory")
    assert _prewarm()

    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    # Pick a grid whose K-split selection (which depends on the SM count and
    # architecture) takes the fused split-K path, so the 64-bit C_tmp offsets
    # are actually exercised.
    sm_count = properties.multi_processor_count
    sm_version = properties.major * 10 + properties.minor
    grid_y = 65
    for grid_x in range(2017, 2017 + sm_count + 1):
        blocks = grid_x * grid_y
        if blocks * 16384 <= 2**31:
            continue
        if sm_version >= 120:
            # sm_120 uses Mtile=64 / Ntile=128 for this large M: 2x the
            # (64, 256) tile count.
            tiles = blocks * 2
            remainder = tiles % sm_count
            if 0 < remainder <= sm_count // 2:
                break
        else:
            remainder = blocks % sm_count
            if 0 < remainder < sm_count // 2:
                break
    else:
        pytest.skip("no split-K shape triggers the workspace boundary on this SM count")
    m, k, n = grid_x * 64, 512, grid_y * 256
    assert m * n > 2**31
    torch.manual_seed(5093)
    weight = (torch.randn(k, n, dtype=torch.float32, device="cuda") * 0.02).to(torch.float16)
    qweight, scales, codes = _pack_gptq_8bit(weight)
    bias = torch.randn(n, dtype=torch.float32, device="cuda")

    mod = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=True, dtype=torch.float16,
    ).cuda()
    mod.qweight.data.copy_(qweight)
    mod.scales.data.copy_(scales)
    mod.bias.data.copy_(bias)
    mod.post_init()

    x = (torch.randn(m, k, dtype=torch.float32, device="cuda") * 0.02).to(torch.float16)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = mod(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert out.shape == (m, n)
    assert torch.isfinite(out).all()
    # The old split-K C_tmp was ~8.0 GiB plus a ~4.0 GiB output. With the
    # grid-aware selector the output is the only large transient allocation.
    assert peak < 6 * 1024**3, f"unexpected transient workspace: {peak / 2**30:.2f} GiB"

    dense = ((codes.double() - 128.0) * scales.double()).to(torch.float16).double()
    for row in (0, 1, m // 2, m - 1):
        ref = x[row].double() @ dense + bias.double()
        rounded = ref.to(torch.float16)
        ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double()
               - rounded.double()).abs()
        excess = ((out[row].double() - ref).abs() - ulp).clamp_min(0)
        assert torch.all(excess <= 2e-3 + 2e-3 * ref.abs()), float(excess.max())


def _fp32_bias_module(dtype: torch.dtype, *, k: int = 4096, n: int = 128,
                      bias_value: float = -32768.0):
    """AllSparkLinear with unit weights and an FP32 bias outside FP16 range."""
    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    codes = torch.full((k, n), 0xFF, dtype=torch.int32, device="cuda")
    scale = torch.full((1, n), 1.0 / 127.0, dtype=dtype, device="cuda")
    shifts = (torch.arange(4, device="cuda", dtype=torch.int32) * 8).view(1, 4, 1)
    qweight = (codes.view(k // 4, 4, n) << shifts).sum(dim=1).to(torch.int32)
    mod = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=True, dtype=dtype,
    ).cuda()
    mod.bias.data.fill_(bias_value)
    mod.to(dtype)
    mod.qweight.data.copy_(qweight.contiguous())
    mod.scales.data.copy_(scale)
    mod.post_init()
    return mod, k, n


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_linear_bias_added_before_output_rounding(dtype):
    """The module keeps the bias wide and adds it inside the FP32 epilogue."""
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    mod, k, n = _fp32_bias_module(dtype)
    x = torch.full((2, k), 16.0, dtype=dtype, device="cuda")
    out = mod(x)
    assert out.dtype == dtype
    assert torch.isfinite(out).all(), "bias was added after the FP16/BF16 rounding"
    torch.testing.assert_close(out, torch.full_like(out, 16.0 * k - 32768.0),
                               rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp32_bias_survives_module_dtype_move(dtype):
    """A dtype move cannot turn an out-of-range FP32 bias into infinity."""
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    mod, k, _ = _fp32_bias_module(dtype, bias_value=-100000.0)
    assert mod.bias.dtype == torch.float32
    assert mod.bias[0].item() == -100000.0
    x = torch.full((2, k), 32.0, dtype=dtype, device="cuda")
    out = mod(x)
    torch.testing.assert_close(out, torch.full_like(out, 32.0 * k - 100000.0),
                               rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_representable_bias_is_handed_to_the_kernel_narrowed(dtype):
    """A bias the activation dtype holds exactly keeps the fast prefill path."""
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    mod, _, _ = _fp32_bias_module(dtype, k=256, n=128, bias_value=-32768.0)
    # The checkpoint-facing buffer keeps its FP32 width ...
    assert mod.bias.dtype == torch.float32
    # ... while the kernel reads the lossless narrow copy.
    kernel_bias = mod._kernel_bias()
    assert kernel_bias.dtype == dtype
    assert torch.equal(kernel_bias.to(torch.float32), mod.bias)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_unrepresentable_bias_stays_fp32_for_the_kernel(dtype):
    """-100000 needs 17 mantissa bits and is outside the FP16 range."""
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    mod, _, _ = _fp32_bias_module(dtype, k=256, n=128, bias_value=-100000.0)
    assert mod._kernel_bias().dtype == torch.float32


def test_kernel_bias_cache_follows_in_place_edits():
    """An in-place bias write must re-derive the kernel buffer."""
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    mod, _, _ = _fp32_bias_module(torch.float16, k=256, n=128, bias_value=0.5)
    assert mod._kernel_bias().dtype == torch.float16
    with torch.no_grad():
        mod.bias.fill_(-100000.0)
    assert mod._kernel_bias().dtype == torch.float32
    with torch.no_grad():
        mod.bias.fill_(0.5)
    assert mod._kernel_bias().dtype == torch.float16
    # A ``.data`` write does not advance the version counter, so the documented
    # invalidation point is ``clear_weight_cache`` (same contract as the packed
    # weight layout).
    with torch.no_grad():
        mod.bias.data.fill_(-100000.0)
    mod.clear_weight_cache()
    assert mod._kernel_bias().dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 17, 64])
def test_narrowed_bias_matches_fp64_oracle(m, dtype):
    """The narrowed buffer must not move the result off the FP64 oracle.

    m spans the fused ``M <= 16`` kernel and the prefill fallback, which is the
    branch the narrow bias selects.
    """
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    k, n = 256, 128
    gen = torch.Generator(device="cuda").manual_seed(4100 + m)
    weight = torch.randn(k, n, dtype=dtype, device="cuda", generator=gen) * 0.02
    scale = (weight.abs().amax(dim=0) / 127).clamp_min(1e-8)
    codes = (weight / scale).round().add(128).clamp(0, 255).to(torch.int32)
    shifts = (torch.arange(4, device="cuda", dtype=torch.int32) * 8).view(1, 4, 1)
    qweight = (codes.view(k // 4, 4, n) << shifts).sum(dim=1).to(torch.int32)

    mod = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=True, dtype=dtype,
    ).cuda()
    mod.qweight.data.copy_(qweight)
    mod.scales.data.copy_(scale.view(1, n).to(dtype))
    # FP32 checkpoint bias whose values are exact in the activation dtype.
    bias = (torch.randn(n, device="cuda", dtype=torch.float32, generator=gen) * 2).to(dtype).float()
    mod.bias.data.copy_(bias)
    mod.post_init()
    assert mod._kernel_bias().dtype == dtype

    x = torch.randn(m, k, dtype=dtype, device="cuda", generator=gen) * 0.02
    out = mod(x)
    # Independent FP64 oracle straight from the uint8 codes and the FP32 bias.
    dense = (codes.double() - 128.0) * scale.double()[None, :]
    ref = x.double() @ dense + bias.double()[None, :]
    assert out.dtype == dtype
    rounded = ref.to(dtype)
    ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double()
           - rounded.double()).abs()
    excess = ((out.double() - ref).abs() - ulp).clamp_min(0)
    assert torch.all(excess <= 2e-3 + 2e-3 * ref.abs()), float(excess.max())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_linear_bias_does_not_expand_persistent_storage(dtype):
    """Bias handling must not add a dense or FP32 weight cache."""
    if not _kernel_supported():
        pytest.skip("AllSpark needs compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    mod, k, _ = _fp32_bias_module(dtype, k=256, n=128)
    packed_bytes = (mod.qweight_packed.numel()
                    + mod.scales_packed.numel() * mod.scales_packed.element_size())
    bias_bytes = mod.bias.numel() * mod.bias.element_size()
    before = {name: t.numel() * t.element_size() for name, t in mod.named_buffers()
              if name != "qzeros_format"}
    x = torch.full((4, k), 16.0, dtype=dtype, device="cuda")
    for _ in range(3):
        mod(x)
        torch.cuda.synchronize()
        after = {name: t.numel() * t.element_size() for name, t in mod.named_buffers()
                 if name != "qzeros_format"}
        assert after == before
    assert sum(before.values()) == packed_bytes + bias_bytes


def _allspark_state(k: int, n: int, dtype: torch.dtype):
    """A loadable AllSpark GPTQ-8bit state dict with an FP32-range bias."""
    codes = torch.full((k, n), 0xFF, dtype=torch.int32)
    scale = torch.full((1, n), 1.0 / 127.0, dtype=dtype)
    shifts = (torch.arange(4, dtype=torch.int32) * 8).view(1, 4, 1)
    qweight = (codes.view(k // 4, 4, n) << shifts).sum(dim=1).to(torch.int32)
    bias = torch.full((n,), -100000.0, dtype=torch.float32)
    return {"qweight": qweight, "scales": scale, "bias": bias}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bias_survives_checkpoint_reload_at_fp32_width(tmp_path, dtype):
    """A loader cast must not narrow the bias the FP32 epilogue depends on."""
    if not _kernel_supported():
        pytest.skip("AllSpark is unavailable on this GPU architecture")

    from safetensors.torch import save_file

    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear
    from gptqmodel.utils.model import load_weights

    k, n = 32, 128
    state = _allspark_state(k, n, dtype)

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = AllSparkLinear(
                bits=8, group_size=-1, desc_act=False, sym=True,
                in_features=k, out_features=n, bias=True, dtype=dtype,
            )

        def tie_weights(self, **_kwargs):
            pass

    checkpoint = tmp_path / "model.safetensors"
    save_file({f"proj.{name}": value for name, value in state.items()}, checkpoint,
              metadata={"format": "pt"})
    restored = Wrapper()
    restored.proj.bias.zero_()
    load_weights(
        restored,
        src=str(checkpoint),
        placement=Placement.single("cpu"),
        dtype=dtype,
        keep_in_fp32_modules=["proj.bias"],
        fp32_bf16_buffer_names=["proj.bias"],
    )
    assert restored.proj.bias.dtype == torch.float32
    assert restored.proj.bias[0].item() == -100000.0
    torch.testing.assert_close(restored.proj.scales, state["scales"], rtol=0, atol=0)
    torch.testing.assert_close(restored.proj.qweight, state["qweight"], rtol=0, atol=0)


def _load_gptq_module(dtype, bias=True, k=256, n=512):
    """A GPTQ AllSpark layer carrying real checkpoint tensors."""
    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    torch.manual_seed(7)
    weight = (torch.randn(k, n, dtype=torch.float32, device="cuda") * 0.02).to(dtype)
    qweight, scales, codes = _pack_gptq_8bit(weight)
    module = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=bias, dtype=dtype,
    ).cuda().to(dtype)
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales)
    if bias:
        module.bias.data.uniform_(-0.01, 0.01)
    return module, qweight, scales, codes


def test_fusion_rejects_checkpoint_sources_split_across_devices():
    """A stale packed view must not make mixed-device sources fusion-eligible."""
    from gptqmodel.models.fusion_kernels import kernel_specs

    if not _kernel_supported():
        pytest.skip("AllSpark requires compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    module, _, _, _ = _load_gptq_module(torch.float16)
    module.post_init()
    module.scales = torch.nn.Parameter(module.scales.detach().cpu(), requires_grad=False)

    assert not module.packed_ready()
    assert "one device" in kernel_specs()[type(module)].shape_error(module)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_module_export_keeps_checkpoint_layout(dtype):
    """``post_init()`` must not drop the checkpoint tensors from the export.

    The kernel layout is derived state; deleting ``qweight``/``scales`` left
    ``state_dict()``/``get_state_dict_for_save()`` with only ``bias`` and made a
    strict reload of the original checkpoint fail.
    """
    from gptqmodel.utils.model import get_state_dict_for_save

    if not _kernel_supported():
        pytest.skip("AllSpark requires compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    module, qweight, scales, codes = _load_gptq_module(dtype)
    pristine = {name: tuple(t.shape) for name, t in module.state_dict().items()}
    assert set(pristine) == {"qweight", "scales", "bias", "qzeros_format"}

    module.post_init()
    assert {name: tuple(t.shape) for name, t in module.state_dict().items()} == pristine
    exported_pristine = {name: shape for name, shape in pristine.items() if name != "qzeros_format"}
    assert {
        name: tuple(entry.shape) for name, entry in get_state_dict_for_save(module).items()
    } == exported_pristine
    # The kernel layout is derived, not part of the checkpoint.
    assert set(dict(module.named_buffers())) == {
        "bias", "qweight_packed", "scales_packed", "qzeros_format",
    }
    assert "qweight_packed" not in dict(module.state_dict())

    x = (torch.randn(4, module.in_features, dtype=torch.float32, device="cuda") * 0.02).to(dtype)
    baseline = module(x).clone()

    # A strict reload of the original checkpoint keeps working after a forward.
    checkpoint = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    module.load_state_dict(checkpoint, strict=True)
    restored = module(x)
    torch.testing.assert_close(restored.float(), baseline.float(), rtol=2e-3, atol=2e-3)

    # The exported checkpoint must load into a fresh module without drop/extra
    # keys: the reported failure mode was a strict load of a bias-only dict.
    fresh, _, _, _ = _load_gptq_module(dtype)
    fresh.load_state_dict(checkpoint, strict=True)
    fresh.post_init()
    torch.testing.assert_close(fresh(x).float(), baseline.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_runtime_state_dict_roundtrip_and_cache_invalidation(dtype):
    """A self round-trip stays valid and stale kernel layout is never served."""
    if not _kernel_supported():
        pytest.skip("AllSpark requires compute capability >= 8.0 or gfx1200/gfx1201")
    assert _prewarm()

    module, qweight, scales, codes = _load_gptq_module(dtype)
    module.post_init()
    x = (torch.randn(2, module.in_features, dtype=torch.float32, device="cuda") * 0.02).to(dtype)
    baseline = module(x).clone()

    runtime_state = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    module.load_state_dict(runtime_state, strict=True)
    # ``load_state_dict`` retires the cache; the next forward re-derives it.
    assert not module.packed_ready()
    torch.testing.assert_close(module(x), baseline, rtol=2e-3, atol=2e-3)
    assert module.packed_ready()

    # Mutating the checkpoint scales must not leave a stale kernel layout.
    with torch.no_grad():
        module.scales.mul_(0.5)
    assert not module.packed_ready()
    ref = (
        x.double() @ ((codes.double() - 128) * (scales.double() * 0.5)).to(dtype).double()
        + module.bias.double()
    )
    torch.testing.assert_close(module(x), ref.to(dtype), rtol=2e-3, atol=2e-3)

    # Weight dtypes are frozen after the first forward
    # (contracts/kernel/forward-dtype.md): the post-forward dtype move is a
    # caller bug and must raise before any tensor changes dtype.
    other = torch.bfloat16 if dtype is torch.float16 else torch.float16
    with pytest.raises(RuntimeError, match="Weight dtypes are frozen"):
        module.to(other)
    assert {name: tensor.dtype for name, tensor in module.state_dict().items()}[
        "scales"
    ] == dtype

    # A fresh module in the other dtype carries the same checkpoint layout.
    fresh, _, _, _ = _load_gptq_module(other)
    assert {name: tensor.shape for name, tensor in fresh.state_dict().items()} == {
        "qweight": torch.Size([64, 512]),
        "scales": torch.Size([1, 512]),
        "bias": torch.Size([512]),
        "qzeros_format": torch.Size([]),
    }


@pytest.mark.skipif(IS_ROCM, reason="tests NVIDIA AllSpark MMA and cuBLAS dispatch")
@pytest.mark.parametrize(("dtype", "scale"), [(torch.float16, 32768.0), (torch.float16, 1.0), (torch.bfloat16, 32768.0)])
def test_cuda_allspark_decoded_coefficient_range(dtype, scale):
    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear
    from gptqmodel.utils.allspark import ALLSPARK_M_CUBLAS_THRESHOLD

    if not _kernel_supported():
        pytest.skip("AllSpark requires a supported NVIDIA GPU")
    k, n = 128, 80
    layer = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, bias=False, dtype=dtype,
    ).cuda().eval()
    # Alternate wide positive, wide negative and zero columns; vary K lanes
    # independently across the N32K16 swizzle.
    codes = 128 + (torch.arange(k, device="cuda")[:, None] % 3 - 1) * (
        torch.arange(n, device="cuda")[None, :] % 4
    )
    shifts = (torch.arange(4, device="cuda") * 8).view(1, 4, 1)
    packed = (codes.view(k // 4, 4, n) << shifts).sum(dim=1).to(torch.int32)
    with torch.no_grad():
        layer.qweight.copy_(packed)
        layer.scales.fill_(scale)
        layer.post_init()
    rows = ALLSPARK_M_CUBLAS_THRESHOLD + 1
    x = torch.zeros((rows, k), dtype=dtype, device="cuda")
    x[::2, 10] = 0.25
    x[1::2, 15] = -0.25

    weight = (codes.double() - 128) * scale
    with torch.inference_mode():
        for batch in (1, 129, rows):
            actual = layer(x[:batch])
            expected = (x[:batch].double() @ weight).to(dtype)
            assert actual.dtype == dtype
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
