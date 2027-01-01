# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import inspect
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

import gptqmodel.models._const as model_const
from gptqmodel.adapter.adapter import Adapter
from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel, GGUFCudaKernel
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel
from gptqmodel.nn_modules.qlinear.machete import MacheteLinear
from gptqmodel.nn_modules.qlinear.machete_awq import AwqMacheteLinear
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear
from gptqmodel.nn_modules.qlinear.swordfish import AwqSwordfishLinear, SwordfishLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear, TorchQuantEmbeddings
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils import importer
from gptqmodel.utils.backend import BACKEND, normalize_backend
from gptqmodel.utils.importer import (
    AUTO_BACKEND_KERNEL_MAPPING,
    _iter_dynamic_contracts,
    auto_select_device,
    build_kernel_support_maps,
    clear_validation_cache,
    expand_selector_device_family,
    iter_quant_linear_kernels,
    normalize_device_placement,
    select_quant_linear,
    validate_quant_linear,
)
from gptqmodel.utils.importer import (
    _normalize_device_selection as normalize_device_device_map,  # shared core; HF bridge vocabulary
)
from gptqmodel.utils.rocm import IS_ROCM
from gptqmodel.utils.threadx import _coerce_device
from gptqmodel.utils.torch import HAS_CUDA, HAS_MPS, HAS_XPU, as_torch_device


@pytest.fixture
def nvidia_runtime(monkeypatch):
    """NVIDIA-specific selector tests must be deterministic on HIP hosts too."""
    monkeypatch.setattr(model_const, "IS_ROCM", False)
    monkeypatch.setattr(importer, "IS_ROCM", False)
    monkeypatch.setattr(torch.version, "hip", None)
    clear_validation_cache()
    yield
    clear_validation_cache()


def _iter_kernel_classes():
    seen = set()
    stack = list(BaseQuantLinear.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        if "CONSTRAINTS" in cls.__dict__:
            yield cls


def _infer_quant_methods(cls):
    supported = getattr(getattr(cls, "CONSTRAINTS", None), "methods", None)
    if supported is None:
        raise ValueError(f"{cls.__name__} is missing CONSTRAINTS.methods.")
    return [
        METHOD(method) if isinstance(method, METHOD) else METHOD(str(method).lower())
        for method in supported
    ]


def _pick_device(cls):
    devices = getattr(getattr(cls, "CONSTRAINTS", None), "devices", [])
    if DEVICE.ALL in devices:
        return DEVICE.CPU
    if DEVICE.CPU in devices:
        return DEVICE.CPU
    if DEVICE.CUDA in devices and HAS_CUDA and not IS_ROCM:
        minimum_capability = getattr(cls, "MIN_COMPUTE_CAPABILITY", None)
        if minimum_capability is not None:
            capability = torch.cuda.get_device_capability(0)
            if capability < tuple(minimum_capability):
                return None
        return DEVICE.CUDA
    if DEVICE.ROCM in devices and IS_ROCM:
        return DEVICE.ROCM
    if DEVICE.XPU in devices and HAS_XPU:
        return DEVICE.XPU
    if DEVICE.MPS in devices and HAS_MPS:
        return DEVICE.MPS
    return None


def test_pick_device_skips_cuda_below_kernel_minimum_capability(monkeypatch):
    class CudaKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA])
        MIN_COMPUTE_CAPABILITY = (12, 1)

    monkeypatch.setattr("tests.kernels.test_selection.HAS_CUDA", True)
    monkeypatch.setattr("tests.kernels.test_selection.IS_ROCM", False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))

    assert _pick_device(CudaKernel) is None


@pytest.mark.parametrize("supports_rocm", [False, True])
def test_pick_device_on_rocm_does_not_probe_nvidia_capability(monkeypatch, supports_rocm):
    class Kernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA, DEVICE.ROCM] if supports_rocm else [DEVICE.CUDA])
        MIN_COMPUTE_CAPABILITY = (8, 0)

    monkeypatch.setattr("tests.kernels.test_selection.HAS_CUDA", True)
    monkeypatch.setattr("tests.kernels.test_selection.IS_ROCM", True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability",
        lambda *a, **k: pytest.fail("NVIDIA capability must not be queried on ROCm"),
    )

    assert _pick_device(Kernel) is (DEVICE.ROCM if supports_rocm else None)


def _pick_group_size(cls):
    group_sizes = list(getattr(getattr(cls, "CONSTRAINTS", None), "group_sizes", None) or [])
    # 128 is the common denominator across CPU and accelerator kernels; the
    # first declared value can be a kernel-family-only size (TorchFused
    # declares 16 for XPU, which its CPU int4pack op rejects).
    if 128 in group_sizes:
        return 128
    for candidate in group_sizes:
        if candidate != -1:
            return candidate
    if group_sizes:
        return group_sizes[0]
    # Some kernels pin their group size in `validate()` instead of declaring
    # CONSTRAINTS.group_sizes (GPTVQ, SpQR). Ask the selector signature.
    parameter = inspect.signature(cls.validate).parameters.get("group_size")
    if parameter is not None and isinstance(parameter.default, int) and not isinstance(
        parameter.default, bool
    ):
        return parameter.default
    return -1


def _pick_desc_act(cls):
    values = list(getattr(getattr(cls, "CONSTRAINTS", None), "desc_act", []))
    return values[0] if values else False


def _pick_sym(cls):
    values = list(getattr(getattr(cls, "CONSTRAINTS", None), "sym", []))
    return values[0] if values else True


def _pick_bits(cls):
    # GGUF kernels gate on the resolved tensor layout, not the bit width:
    # width 4 is Q4_0 by default, which the fused Triton kernel rejects.
    # Ask for a layout every current GGUF kernel accepts instead.
    if getattr(getattr(cls, "CONSTRAINTS", None), "gguf_qtypes", None):
        return "q4_k"
    supported_bits = list(getattr(getattr(cls, "CONSTRAINTS", None), "bits", []))
    for candidate in supported_bits:
        if candidate in {2, 3, 4, 5, 6, 8}:
            return candidate
    return None


def _force_auto_candidates_valid(monkeypatch, method, fmt):
    for cls in set(AUTO_BACKEND_KERNEL_MAPPING[method][fmt].values()):
        monkeypatch.setattr(
            cls,
            "cached_validate_once",
            classmethod(lambda qlinear_cls: (True, None)),
        )


def test_auto_select_normalizes_torch_device_before_device_prefilter(monkeypatch):
    # Assert the NVIDIA-family mapping; a ROCm host maps ``cuda`` to ROCM.
    monkeypatch.setattr(importer, "IS_ROCM", False)

    class CudaKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA])

        @classmethod
        def validate(cls, **_):
            return True, None

    class AnyDeviceKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.ALL])

        @classmethod
        def validate(cls, **_):
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict(
            [
                (BACKEND.QQQ, CudaKernel),
                (BACKEND.QQQ_TORCH, AnyDeviceKernel),
            ]
        ),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=torch.device("cuda:0"),
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is CudaKernel


@pytest.mark.parametrize("selector", ["cuda", "cuda:3", 0, torch.device("cuda:0"), DEVICE.CUDA])
def test_rocm_normalizes_cuda_selectors_to_rocm(monkeypatch, selector):
    """HIP reuses the CUDA namespace, so ``cuda`` means the AMD accelerator."""

    monkeypatch.setattr(model_const, "IS_ROCM", True)
    monkeypatch.setattr(model_const, "HAS_CUDA", True)

    assert model_const.normalize_device(selector) is DEVICE.ROCM


def test_rocm_support_family_stays_explicit(monkeypatch):
    """ROCm must stay ``DEVICE.ROCM``; never be rewritten back to ``DEVICE.CUDA``."""

    monkeypatch.setattr(model_const, "IS_ROCM", True)
    monkeypatch.setattr(model_const, "HAS_CUDA", True)

    for selector in ("cuda", DEVICE.ROCM):
        family = model_const.normalize_device(selector)
        assert family is DEVICE.ROCM
        # The concrete device is resolved through the enum's own mapping.
        assert family.to_torch_device() == torch.device("cuda:0")


def test_rocm_auto_select_device_is_the_explicit_rocm_family(monkeypatch):
    """The auto-selected default must be the AMD family, not NVIDIA CUDA."""

    monkeypatch.setattr(importer, "IS_ROCM", True)
    monkeypatch.setattr(importer, "HAS_CUDA", True)

    device = auto_select_device(None, BACKEND.AUTO)
    assert device is DEVICE.ROCM
    assert importer.selector_device_family(device) is DEVICE.ROCM
    assert device.to_torch_device() == torch.device("cuda:0")


def test_rocm_family_resolves_at_the_torch_boundary(monkeypatch):
    """``DEVICE.ROCM`` must be usable wherever a concrete device is required."""

    monkeypatch.setattr(model_const, "IS_ROCM", True)
    monkeypatch.setattr(model_const, "HAS_CUDA", True)

    assert as_torch_device(DEVICE.ROCM) == torch.device("cuda")
    # Kernel validation maps HIP's ``cuda`` namespace to the ROCm family too,
    # so a concrete ``cuda:N`` target cannot pass a CUDA-only family gate.
    from gptqmodel.nn_modules.qlinear import _device_family as kernel_device_family
    assert kernel_device_family(torch.device("cuda:0")) is DEVICE.ROCM
    assert kernel_device_family(DEVICE.CUDA) is DEVICE.ROCM
    # The thread pool keeps the family spelling so family-wide locks still
    # cover every visible ROCm device rather than only ordinal 0.
    assert _coerce_device(DEVICE.ROCM) == torch.device("cuda")


@pytest.mark.parametrize("selector", ["cuda", "cuda:3", DEVICE.CUDA, torch.device("cuda:3")])
def test_rocm_direct_kernel_validation_rejects_cuda_only_kernel(monkeypatch, selector):
    monkeypatch.setattr(model_const, "IS_ROCM", True)

    with pytest.raises(NotImplementedError, match="only supports"):
        ExllamaV2Linear.validate_device(selector)


@pytest.mark.parametrize("selector", ["cuda", "cuda:3", DEVICE.CUDA, torch.device("cuda:3")])
def test_cuda_direct_kernel_validation_accepts_cuda_selectors(monkeypatch, selector):
    monkeypatch.setattr(model_const, "IS_ROCM", False)

    ExllamaV2Linear.validate_device(selector)


@pytest.mark.parametrize("selector", ["cuda", "cuda:3", 0, torch.device("cuda:0")])
def test_rocm_cuda_selector_never_picks_cuda_only_kernel(monkeypatch, selector):
    """A CUDA-only kernel must not pass the family gate for a ROCm selector."""

    class CudaOnlyKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA])

        @classmethod
        def validate(cls, **_):
            return True, None

    class PortableKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.ALL])

        @classmethod
        def validate(cls, **_):
            return True, None

    monkeypatch.setattr(model_const, "IS_ROCM", True)
    monkeypatch.setattr(model_const, "HAS_CUDA", True)
    monkeypatch.setattr(importer, "IS_ROCM", True)
    monkeypatch.setattr(importer, "HAS_CUDA", True)

    device = model_const.normalize_device(selector)
    assert device is DEVICE.ROCM

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict(
            [
                (BACKEND.QQQ, CudaOnlyKernel),
                (BACKEND.QQQ_TORCH, PortableKernel),
            ]
        ),
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=device,
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
    )

    assert selected is PortableKernel
    assert selected is not CudaOnlyKernel


def test_rocm_device_never_selects_marlin():
    """The ROCm family must not resolve to the CUDA-only Marlin kernel."""

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.ROCM,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )

    assert selected is not MarlinLinear


def test_role_only_kernel_is_excluded_from_backend_discovery():
    assert (KERNEL_FEATURE.BACKEND_SELECTION in TorchQuantEmbeddings.SUPPORTS) is False
    assert TorchQuantEmbeddings not in iter_quant_linear_kernels()
    auto_mapping, _ = build_kernel_support_maps()
    assert all(
        TorchQuantEmbeddings not in backend_mapping.values()
        for format_mapping in auto_mapping.values()
        for backend_mapping in format_mapping.values()
    )


CASES = []
for kernel_cls in sorted(_iter_kernel_classes(), key=lambda cls: cls.__name__):
    if KERNEL_FEATURE.BACKEND_SELECTION not in getattr(kernel_cls, "SUPPORTS", ()):
        continue
    for method in _infer_quant_methods(kernel_cls):
        for fmt in kernel_cls.CONSTRAINTS.formats:
            CASES.append((kernel_cls, method, fmt))


@pytest.mark.parametrize("kernel_cls,method,fmt", CASES)
def test_select_quant_linear_smoke(kernel_cls, method, fmt):
    device = _pick_device(kernel_cls)
    if device is None:
        pytest.skip(f"No supported device available for {kernel_cls.__name__}.")

    ok, err = kernel_cls.cached_validate_once()
    if not ok:
        pytest.skip(f"{kernel_cls.__name__} unavailable: {err}")

    pack_dtype = kernel_cls.CONSTRAINTS.pack_dtypes[0]
    bits = _pick_bits(kernel_cls)
    if bits is None:
        pytest.skip(f"No selector-compatible bit-width available for {kernel_cls.__name__}.")
    group_size = _pick_group_size(kernel_cls)
    desc_act = _pick_desc_act(kernel_cls)
    sym = _pick_sym(kernel_cls)

    qlinear_cls = select_quant_linear(
        bits=bits,
        group_size=group_size,
        desc_act=desc_act,
        sym=sym,
        device=device,
        backend=kernel_cls.CONSTRAINTS.backends[0],
        format=fmt,
        quant_method=method,
        pack_dtype=pack_dtype,
    )

    assert qlinear_cls is kernel_cls


@pytest.mark.parametrize("fmt", [FORMAT.GPTQ, FORMAT.GPTQ_V2])
def test_cpu_auto_select_prioritizes_avx512_then_torch_aten_for_gptq(monkeypatch, fmt):
    _force_auto_candidates_valid(monkeypatch, METHOD.GPTQ, fmt)

    candidates = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=fmt,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    if TorchCpuAvx512Linear in candidates:
        assert candidates.index(TorchCpuAvx512Linear) < candidates.index(TorchAtenLinear)
    else:
        assert candidates[0] is TorchAtenLinear


def test_cpu_auto_select_prioritizes_avx512_then_torch_aten_for_awq(monkeypatch):
    _force_auto_candidates_valid(monkeypatch, METHOD.AWQ, FORMAT.GEMM)

    candidates = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    if TorchCpuAvx512AwqLinear in candidates:
        assert candidates.index(TorchCpuAvx512AwqLinear) < candidates.index(
            TorchAtenAwqLinear
        )
    else:
        assert candidates[0] is TorchAtenAwqLinear


def test_select_quant_linear_defaults_pack_dtype_for_cpu():
    """Omitting ``pack_dtype`` resolves the layout default instead of failing."""

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack=False,
    )

    assert torch.int32 in selected.CONSTRAINTS.pack_dtypes
    # The AVX512-BF16 kernel is optional; without it the portable Torch-Aten
    # kernel is the CPU AUTO result.
    if not TorchCpuAvx512Linear.cached_validate_once()[0]:
        assert selected is TorchAtenLinear


def test_select_quant_linear_defaults_tt_blockfloat_pack_dtype():
    selected = select_quant_linear(
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        format=FORMAT.TT_BLOCKFLOAT,
        quant_method=METHOD.TT_BLOCKFLOAT,
        in_features=128,
        out_features=128,
    )

    assert selected is TTBlockfloatLinear


@pytest.mark.parametrize(
    ("method", "fmt", "expected"),
    [
        (METHOD.GPTQ, FORMAT.GPTQ, torch.int32),
        (METHOD.AWQ, FORMAT.GEMM, torch.int32),
        (METHOD.AWQ, FORMAT.GEMV_FAST, torch.int16),
        (METHOD.AWQ, FORMAT.LLM_AWQ, torch.int16),
        (METHOD.TT_BLOCKFLOAT, FORMAT.TT_BLOCKFLOAT, torch.uint8),
        (METHOD.MACAQ, FORMAT.MXFP4, torch.uint8),
        (METHOD.SINQ, FORMAT.SINQ, torch.int32),
    ],
)
def test_default_pack_dtype_matches_on_disk_layout(method, fmt, expected):
    assert importer._default_pack_dtype(method, fmt) is expected


def test_select_quant_linear_explicit_pack_dtype_wins_over_default():
    """An explicit ``pack_dtype`` is still validated as given."""

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack=False,
        pack_dtype=torch.int8,
    )

    assert torch.int8 in selected.CONSTRAINTS.pack_dtypes
    # The int32-only Torch-Aten kernel cannot read int8 words.
    assert selected is not TorchAtenLinear


def test_hf_v2_llm_awq_ignores_stale_meta_pack_dtype():
    """llm-awq stores int16 words; a stale meta value must not override it."""

    selected = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        format=FORMAT.LLM_AWQ,
        quant_method=METHOD.AWQ,
        meta={"pack_dtype": "int32"},
        device_map={"": "cpu"},
        pack=False,
    )

    assert selected.CONSTRAINTS.pack_dtypes == (torch.int16,)


@pytest.fixture
def default_torch_dtype():
    """Set the process default dtype for one test and restore it afterwards."""

    original = torch.get_default_dtype()

    def _set(dtype):
        torch.set_default_dtype(dtype)
        return dtype

    try:
        yield _set
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize(
    ("method", "fmt", "bf16_only_cls"),
    [
        (METHOD.GPTQ, FORMAT.GPTQ, TorchCpuAvx512Linear),
        (METHOD.AWQ, FORMAT.GEMM, TorchCpuAvx512AwqLinear),
    ],
)
def test_hf_bridge_cpu_auto_resolves_default_dtype_6169(
    monkeypatch, default_torch_dtype, method, fmt, bf16_only_cls
):
    """The HF bridge must not load an FP16 model on a BF16-only CPU kernel.

    transformers/optimum never pass the model dtype, but they call the
    selector inside transformers' ``local_torch_dtype`` window, which sets the
    process default dtype to the model dtype. Before #6169 the bridge dropped
    that signal, so AUTO on an AVX512-BF16 host returned the BF16-only kernel
    for an FP16 checkpoint and every forward used its dense dequant fallback.
    """

    recorded = []
    real_select = importer.select_quant_linear

    def recording_select(**kwargs):
        recorded.append(kwargs.get("dtype"))
        return real_select(**kwargs)

    monkeypatch.setattr(importer, "select_quant_linear", recording_select)

    default_torch_dtype(torch.float16)
    selected = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=method == METHOD.GPTQ,
        format=fmt,
        quant_method=method,
        device_map={"": "cpu"},
        pack=False,
    )

    # The bridge resolved the dtype it never received, and AUTO honoured the
    # kernels' CONSTRAINTS.dtypes instead of taking the BF16-only AVX512 kernel.
    # A shape-blind AUTO selection may add the pre-selected padding fallback
    # (#6336); every selection must still receive the resolved dtype.
    assert recorded and all(dtype is torch.float16 for dtype in recorded)
    assert selected.supports_dtype(torch.float16)
    assert selected is not bf16_only_cls


def test_hf_bridge_cpu_auto_keeps_bf16_kernel(default_torch_dtype):
    """The BF16 default dtype keeps the AVX512-BF16 fast path (#6169)."""

    default_torch_dtype(torch.bfloat16)
    selected = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        device_map={"": "cpu"},
        pack=False,
        in_features=128,
    )

    assert selected.supports_dtype(torch.bfloat16)
    if TorchCpuAvx512Linear.cached_validate_once()[0]:
        assert selected is TorchCpuAvx512Linear


def test_hf_bridge_v1_cpu_auto_resolves_default_dtype_6169(
    monkeypatch, default_torch_dtype
):
    """The legacy GPTQ bridge entry point resolves the same dtype (#6169)."""

    recorded = []
    real_select = importer.select_quant_linear

    def recording_select(**kwargs):
        recorded.append(kwargs.get("dtype"))
        return real_select(**kwargs)

    monkeypatch.setattr(importer, "select_quant_linear", recording_select)

    default_torch_dtype(torch.float16)
    selected = importer.hf_select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        checkpoint_format="gptq",
        device_map={"": "cpu"},
        pack=False,
    )

    # The dispatcher may add the pre-selected padding fallback (#6336); every
    # selection must still receive the resolved dtype.
    assert recorded and all(dtype is torch.float16 for dtype in recorded)
    assert selected.supports_dtype(torch.float16)
    assert selected is not TorchCpuAvx512Linear


@pytest.mark.parametrize(
    ("method", "fmt"),
    [(METHOD.GPTQ, FORMAT.GPTQ), (METHOD.AWQ, FORMAT.GEMM)],
)
def test_hf_bridge_selects_inside_transformers_dtype_window_6169(method, fmt):
    """The production call context is transformers' dtype window (#6169).

    ``from_pretrained`` calls ``hf_quantizer.preprocess_model`` inside
    ``local_torch_dtype(model_dtype)``. The bridge must resolve that dtype and
    still work while the window holds the global-state writer.
    """

    from transformers.modeling_utils import local_torch_dtype

    before = torch.get_default_dtype()
    with local_torch_dtype(torch.float16):
        assert torch.get_default_dtype() is torch.float16
        selected = importer.hf_select_quant_linear_v2(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=method == METHOD.GPTQ,
            format=fmt,
            quant_method=method,
            device_map={"": "cpu"},
            pack=False,
        )

    assert torch.get_default_dtype() is before
    assert selected.supports_dtype(torch.float16)


def test_hf_bridge_cpu_explicit_dtype_wins_over_default(default_torch_dtype):
    """An explicit ``dtype`` still overrides the process default (#6169)."""

    default_torch_dtype(torch.bfloat16)
    selected = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        dtype=torch.float16,
        device_map={"": "cpu"},
        pack=False,
    )

    assert selected.supports_dtype(torch.float16)
    assert selected is not TorchCpuAvx512Linear


@pytest.mark.parametrize(
    ("method", "fmt"),
    [(METHOD.GPTQ, FORMAT.GPTQ), (METHOD.AWQ, FORMAT.GEMM)],
)
def test_hf_bridge_fp16_cpu_kernel_forwards_6169(
    default_torch_dtype, method, fmt
):
    """The bridge-selected FP16 CPU kernel runs an FP16 forward (#6169).

    Before the fix the bridge returned a kernel that declares itself BF16-only,
    so an FP16 model fell into that kernel's dense dequant fallback. The
    selected kernel must both declare FP16 support and serve the activation.
    """

    default_torch_dtype(torch.float16)
    kernel_cls = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        format=fmt,
        quant_method=method,
        device_map={"": "cpu"},
        pack=False,
    )
    assert kernel_cls.supports_dtype(torch.float16)

    layer = kernel_cls(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=128,
        out_features=64,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    layer.post_init()
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(0.01)
    if method == METHOD.GPTQ:
        layer.g_idx = torch.arange(128, dtype=torch.int32) // 32

    out = layer(torch.randn(2, 128, dtype=torch.float16))

    assert tuple(out.shape) == (2, 64)
    assert out.dtype is torch.float16
    assert torch.isfinite(out).all()


def test_hf_bridge_does_not_default_dtype_for_non_cpu(monkeypatch, default_torch_dtype):
    """Non-CPU placements keep the previous dtype-free selection (#6169)."""

    recorded = []

    def stub_select(**kwargs):
        recorded.append(kwargs.get("dtype"))
        return TorchLinear

    monkeypatch.setattr(importer, "select_quant_linear", stub_select)

    default_torch_dtype(torch.float16)
    selected = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        device_map={"": "cuda:0"},
        pack=False,
    )

    assert selected is TorchLinear
    assert recorded == [None]


@pytest.mark.parametrize("ambient", [torch.float32, torch.float64])
def test_hf_bridge_leaves_non_half_default_dtype_alone(
    monkeypatch, default_torch_dtype, ambient
):
    """FP32/FP64 defaults keep the previous CPU AUTO ranking (#6169).

    Only the half dtypes are resolved from the ambient default. FP32 has a
    single CPU candidate (``TorchFusedLinear``) whose availability is narrower
    than the half kernels', and a caller-set default such as ``float64`` is not
    a model dtype at all, so neither may turn into a selection error.
    """

    recorded = []

    def stub_select(**kwargs):
        recorded.append(kwargs.get("dtype"))
        return TorchLinear

    monkeypatch.setattr(importer, "select_quant_linear", stub_select)

    default_torch_dtype(ambient)
    selected = importer.hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        device_map={"": "cpu"},
        pack=False,
    )

    assert selected is TorchLinear
    assert recorded == [None]


def test_cpu_auto_select_prioritizes_cpp_kernel_for_gguf(monkeypatch):
    _force_auto_candidates_valid(monkeypatch, METHOD.GGUF, FORMAT.GGUF)

    candidates = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    assert candidates[0] is GGUFCppKernel
    assert GGUFTorchLinear in candidates


def test_cuda_auto_select_prioritizes_triton_then_cpp_then_torch_for_gguf(monkeypatch, nvidia_runtime):
    # Assert the NVIDIA-family ordering; a ROCm host maps ``cuda`` to ROCM.
    monkeypatch.setattr(importer, "IS_ROCM", False)
    _force_auto_candidates_valid(monkeypatch, METHOD.GGUF, FORMAT.GGUF)

    candidates = select_quant_linear(
        bits="q4_k",
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    assert candidates[0] is GGUFTritonKernel
    assert candidates[1] is GGUFCudaKernel
    assert candidates[2] is GGUFTorchLinear


class _TrainableAutoKernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.TRAINING])
    from types import SimpleNamespace
    CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], backends=[BACKEND.GPTQ_TORCH])

    @classmethod
    def validate(cls, **_):
        return True, None


class _InferenceOnlyAutoKernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([])
    from types import SimpleNamespace
    CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], backends=[BACKEND.MARLIN])

    @classmethod
    def validate(cls, **_):
        return True, None


def _install_auto_candidates(monkeypatch, method, fmt, candidates):
    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[method],
        fmt,
        OrderedDict(candidates),
    )


@pytest.mark.parametrize(
    ("method", "fmt", "inference_backend", "trainable_backend"),
    (
        (METHOD.GPTQ, FORMAT.GPTQ, BACKEND.MARLIN, BACKEND.GPTQ_TORCH),
        (METHOD.AWQ, FORMAT.GEMM, BACKEND.MARLIN, BACKEND.AWQ_TORCH),
    ),
)
def test_cpu_auto_prefers_trainable_kernel_over_higher_priority_inference_kernel(
    monkeypatch,
    method,
    fmt,
    inference_backend,
    trainable_backend,
):
    # HF/optimum load with BACKEND.AUTO and PEFT then calls model.train().
    # AUTO must not hand back an inference-only CPU kernel when a trainable
    # kernel is available, even if the inference kernel has higher priority.
    _install_auto_candidates(
        monkeypatch,
        method,
        fmt,
        [
            (inference_backend, _InferenceOnlyAutoKernel),
            (trainable_backend, _TrainableAutoKernel),
        ],
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=fmt,
        quant_method=method,
        pack_dtype=torch.int32,
    )

    assert selected is _TrainableAutoKernel


@pytest.mark.parametrize(
    ("method", "fmt", "inference_backend"),
    (
        (METHOD.GPTQ, FORMAT.GPTQ, BACKEND.MARLIN),
        (METHOD.AWQ, FORMAT.GEMM, BACKEND.MARLIN),
    ),
)
def test_cpu_auto_keeps_inference_only_kernel_when_no_trainable_kernel(
    monkeypatch,
    method,
    fmt,
    inference_backend,
):
    # AUTO must still load inference-only checkpoints on hosts where no
    # trainable kernel supports the checkpoint contract.
    _install_auto_candidates(
        monkeypatch,
        method,
        fmt,
        [(inference_backend, _InferenceOnlyAutoKernel)],
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=fmt,
        quant_method=method,
        pack_dtype=torch.int32,
    )

    assert selected is _InferenceOnlyAutoKernel


def test_cpu_auto_multi_select_lists_trainable_kernels_first(monkeypatch):
    _install_auto_candidates(
        monkeypatch,
        METHOD.GPTQ,
        FORMAT.GPTQ,
        [
            (BACKEND.MARLIN, _InferenceOnlyAutoKernel),
            (BACKEND.GPTQ_TORCH, _TrainableAutoKernel),
        ],
    )

    candidates = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    assert candidates == [_TrainableAutoKernel, _InferenceOnlyAutoKernel]


def test_cuda_auto_keeps_priority_order_for_inference_only_kernels(monkeypatch):
    # Assert the NVIDIA-family ordering; a ROCm host maps ``cuda`` to ROCM.
    monkeypatch.setattr(importer, "IS_ROCM", False)
    # Accelerator AUTO must keep selecting Marlin/ExLlama-class kernels; the
    # trainable preference is a CPU-only safeguard.
    class CudaInferenceOnlyKernel(_InferenceOnlyAutoKernel):
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA])

    class CudaTrainableKernel(_TrainableAutoKernel):
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA])

    _install_auto_candidates(
        monkeypatch,
        METHOD.GPTQ,
        FORMAT.GPTQ,
        [
            (BACKEND.MARLIN, CudaInferenceOnlyKernel),
            (BACKEND.GPTQ_TORCH, CudaTrainableKernel),
        ],
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )

    assert selected is CudaInferenceOnlyKernel


def test_inference_only_kernel_train_error_names_trainable_backend():
    class InferenceOnlyLayer(BaseQuantLinear):
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.name = "fake.inference_only"

    layer = InferenceOnlyLayer()
    layer.eval()

    with pytest.raises(NotImplementedError, match="auto_trainable"):
        layer.train(True)


def test_cuda_auto_select_prioritizes_triton_then_torch_for_sign_only_gguf(monkeypatch, nvidia_runtime):
    # Assert the NVIDIA-family ordering; a ROCm host maps ``cuda`` to ROCM.
    monkeypatch.setattr(importer, "IS_ROCM", False)
    _force_auto_candidates_valid(monkeypatch, METHOD.GGUF, FORMAT.GGUF)

    candidates = select_quant_linear(
        bits=1,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    assert candidates[0] is GGUFTritonKernel
    # GGUFCudaKernel advertises 1-bit since #3434 and ggml's CUDA backend
    # handles sign-only Q1_0 (the only 1-bit type AUTO can route here). AUTO
    # still prefers Triton, so it must only appear after it.
    assert GGUFCudaKernel in candidates
    assert candidates.index(GGUFCudaKernel) > candidates.index(GGUFTritonKernel)


def test_cpu_pack_auto_select_skips_cpp_kernel_for_gguf(monkeypatch):
    _force_auto_candidates_valid(monkeypatch, METHOD.GGUF, FORMAT.GGUF)

    candidates = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack=True,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    assert GGUFCppKernel not in candidates
    assert candidates[0] is GGUFTorchLinear


def test_cuda_pack_auto_select_prioritizes_triton_for_gguf(monkeypatch):
    _force_auto_candidates_valid(monkeypatch, METHOD.GGUF, FORMAT.GGUF)

    candidates = select_quant_linear(
        bits="q4_k",
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack=True,
        pack_dtype=torch.int32,
        multi_select=True,
    )

    assert candidates[0] is GGUFTritonKernel
    assert GGUFCudaKernel not in candidates
    assert GGUFTorchLinear in candidates


def test_explicit_gguf_cpu_backend_selects_cpp_kernel(monkeypatch):
    monkeypatch.setattr(
        GGUFCppKernel,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.GGUF_CPP_CPU,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is GGUFCppKernel


def test_explicit_gguf_cuda_backend_selects_cuda_kernel(monkeypatch, nvidia_runtime):
    monkeypatch.setattr(
        GGUFCudaKernel,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.GGUF_CPP_CUDA,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is GGUFCudaKernel


def test_explicit_gguf_torch_backend_selects_torch_kernel():
    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.GGUF_TORCH,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is GGUFTorchLinear


def test_explicit_gguf_triton_backend_selects_triton_kernel(monkeypatch):
    monkeypatch.setattr(
        GGUFTritonKernel,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    qlinear_cls = select_quant_linear(
        bits="q4_k",
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.GGUF_TRITON,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is GGUFTritonKernel


def test_explicit_awq_marlin_backend_selects_asymmetric_kernel(monkeypatch):
    monkeypatch.setattr(
        AwqMarlinLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqMarlinLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend=BACKEND.MARLIN,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is AwqMarlinLinear


def test_marlin_backend_routes_gptq_sub_kernel_by_format(monkeypatch):
    monkeypatch.setattr(
        MarlinLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        MarlinLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    for fmt in (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.MARLIN):
        qlinear_cls = select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            device=DEVICE.CUDA,
            backend=BACKEND.MARLIN,
            format=fmt,
            quant_method=METHOD.GPTQ,
            pack_dtype=torch.int32,
        )

        assert qlinear_cls is MarlinLinear


def test_marlin_backend_routes_awq_sub_kernel_by_format(monkeypatch):
    monkeypatch.setattr(
        AwqMarlinLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqMarlinLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    for fmt in (FORMAT.GEMM, FORMAT.MARLIN):
        qlinear_cls = select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=False,
            device=DEVICE.CUDA,
            backend=BACKEND.MARLIN,
            format=fmt,
            quant_method=METHOD.AWQ,
            pack_dtype=torch.int32,
        )

        assert qlinear_cls is AwqMarlinLinear


def test_legacy_marlin_backend_strings_route_to_shared_kernels(monkeypatch):
    monkeypatch.setattr(
        MarlinLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        MarlinLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )
    monkeypatch.setattr(
        AwqMarlinLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqMarlinLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    gptq_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend="gptq_marlin",
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )
    awq_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend="awq_marlin",
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )

    assert gptq_cls is MarlinLinear
    assert awq_cls is AwqMarlinLinear


def test_explicit_awq_machete_backend_selects_asymmetric_kernel(monkeypatch):
    monkeypatch.setattr(
        AwqMacheteLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqMacheteLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend=BACKEND.MACHETE,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is AwqMacheteLinear


def test_explicit_gptq_machete_backend_selects_asymmetric_kernel(monkeypatch):
    monkeypatch.setattr(
        MacheteLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        MacheteLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend=BACKEND.MACHETE,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is MacheteLinear


def test_machete_backend_routes_gptq_sub_kernel_by_format(monkeypatch):
    monkeypatch.setattr(
        MacheteLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        MacheteLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.MACHETE,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is MacheteLinear


def test_machete_backend_routes_awq_sub_kernel_by_format(monkeypatch):
    monkeypatch.setattr(
        AwqMacheteLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqMacheteLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    for fmt in (FORMAT.GEMM, FORMAT.MARLIN):
        qlinear_cls = select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=False,
            device=DEVICE.CUDA,
            backend=BACKEND.MACHETE,
            format=fmt,
            quant_method=METHOD.AWQ,
            pack_dtype=torch.int32,
        )

        assert qlinear_cls is AwqMacheteLinear


def test_legacy_machete_backend_strings_route_to_shared_kernels(monkeypatch):
    monkeypatch.setattr(
        MacheteLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        MacheteLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )
    monkeypatch.setattr(
        AwqMacheteLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqMacheteLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    gptq_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend="gptq_machete",
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )
    awq_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend="awq_machete",
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )

    assert gptq_cls is MacheteLinear
    assert awq_cls is AwqMacheteLinear


def test_swordfish_backend_routes_gptq_sub_kernel_by_format(monkeypatch):
    monkeypatch.setattr(
        SwordfishLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        SwordfishLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.SWORDFISH,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is SwordfishLinear


def test_swordfish_backend_routes_awq_sub_kernel_by_format(monkeypatch):
    monkeypatch.setattr(
        AwqSwordfishLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqSwordfishLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend=BACKEND.SWORDFISH,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is AwqSwordfishLinear


def test_legacy_swordfish_backend_strings_route_to_shared_kernels(monkeypatch):
    monkeypatch.setattr(
        SwordfishLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        SwordfishLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )
    monkeypatch.setattr(
        AwqSwordfishLinear,
        "cached_validate_once",
        classmethod(lambda qlinear_cls: (True, None)),
    )
    monkeypatch.setattr(
        AwqSwordfishLinear,
        "validate_device",
        classmethod(lambda qlinear_cls, _device: None),
    )

    gptq_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend="gptq_swordfish",
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )
    awq_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        device=DEVICE.CUDA,
        backend="awq_swordfish",
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )

    assert gptq_cls is SwordfishLinear
    assert awq_cls is AwqSwordfishLinear


def test_torch_fused_auto_device_prefers_xpu_or_cpu(monkeypatch):
    monkeypatch.setattr(importer, "HAS_CUDA", True)
    monkeypatch.setattr(importer, "HAS_XPU", False)
    monkeypatch.setattr(importer, "HAS_MPS", False)

    assert auto_select_device(None, BACKEND.TORCH_FUSED) is DEVICE.CPU
    assert auto_select_device(None, BACKEND.TORCH_FUSED_AWQ) is DEVICE.CPU


def test_gguf_accepts_generic_torch_backend_as_gguf_torch_kernel():
    """The generic ``torch`` alias must resolve to GGUF's own torch kernel.

    ``TorchLinear`` only declares ``METHOD.GPTQ``, so the selector can never
    serve a GGUF checkpoint from the generic Torch kernel. The legacy alias
    therefore resolves to the GGUF-specific torch kernel instead of raising
    the misleading ``Unsupported backend: BACKEND.TORCH`` error.
    """

    assert METHOD.GGUF not in TorchLinear.CONSTRAINTS.methods
    assert normalize_backend(BACKEND.TORCH, quant_method=METHOD.GGUF) is BACKEND.GGUF_TORCH

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.TORCH,
        format=FORMAT.GGUF,
        quant_method=METHOD.GGUF,
        pack_dtype=torch.int32,
    )

    assert qlinear_cls is GGUFTorchLinear
    assert qlinear_cls is not TorchLinear


def test_iter_dynamic_contracts_yields_base_and_distinct_overrides():
    dynamic = {
        "+:^lm_head$": {"bits": 4, "group_size": 64},
        "+:^embed_tokens$": {"bits": 4, "group_size": 64},
        "model.layers.0.self_attn.q_proj": {"bits": 2, "sym": False},
    }
    contracts = list(
        _iter_dynamic_contracts(
            dynamic=dynamic,
            bits=3,
            group_size=32,
            desc_act=True,
            sym=True,
            pack_dtype=torch.int32,
            format_value=FORMAT.GPTQ,
        )
    )
    assert len(contracts) == 3
    assert {"bits": 3, "group_size": 32, "desc_act": True, "sym": True, "pack_dtype": torch.int32} in contracts
    assert {"bits": 4, "group_size": 64, "desc_act": True, "sym": True, "pack_dtype": torch.int32} in contracts
    assert {"bits": 2, "group_size": 32, "desc_act": True, "sym": False, "pack_dtype": torch.int32} in contracts


def test_select_quant_linear_multi_select_expands_dynamic_contracts(monkeypatch, nvidia_runtime):
    """A 4-bit dynamic override must be visible to kernels that only support 4-bit weights,
    even when the base quantize config is 3-bit."""
    # Assert the NVIDIA-family kernel set; a ROCm host maps ``cuda`` to ROCM.
    monkeypatch.setattr(importer, "IS_ROCM", False)
    _force_auto_candidates_valid(monkeypatch, METHOD.GPTQ, FORMAT.GPTQ)
    # Marlin validates device compute capability before accepting the contract.
    monkeypatch.setattr(MarlinLinear, "validate_device", classmethod(lambda cls, _device: None))

    dynamic = {
        "model.layers.0.mlp.down_proj": {"bits": 4, "group_size": 128, "sym": True, "desc_act": False},
        "model.layers.0.mlp.up_proj": {"bits": 3, "group_size": 128, "sym": True, "desc_act": False},
    }
    candidates = select_quant_linear(
        bits=3,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        dtype=torch.float16,
        dynamic=dynamic,
        multi_select=True,
    )
    # The 4-bit contract enables 4-bit-only kernels; the 3-bit contract and base
    # config keep 3-bit-capable kernels; Torch covers all widths.
    assert MarlinLinear in candidates
    assert ExllamaV2Linear in candidates
    assert TorchLinear in candidates


def test_select_quant_linear_single_select_keeps_model_wide_kernel(monkeypatch):
    """Single-select must return one kernel that is compatible with the whole model,
    including the base bits, so 4-bit-only kernels are not chosen here."""
    _force_auto_candidates_valid(monkeypatch, METHOD.GPTQ, FORMAT.GPTQ)

    dynamic = {
        "model.layers.0.mlp.down_proj": {"bits": 4, "group_size": 128, "sym": True, "desc_act": False},
    }
    selected = select_quant_linear(
        bits=3,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        dtype=torch.float16,
        dynamic=dynamic,
    )
    # Marlin/Exllama do not support base bits=3, so the model-wide kernel
    # must be TorchLinear, which supports both the base 3-bit and dynamic 4-bit layers.
    assert selected is TorchLinear


def test_auto_portable_fallback_tries_later_reader_after_validation_failure(monkeypatch):
    """A rejected portable reader must not mask the next eligible reader."""

    calls = []

    class InvalidAutoKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU])

        @classmethod
        def validate(cls, **_):
            return False, NotImplementedError("AUTO candidate unavailable")

    class FirstFallback:
        TRAITS = frozenset([KERNEL_TRAIT.PORTABLE_FALLBACK])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], methods=[METHOD.QQQ], formats={FORMAT.QQQ: 0})

        @classmethod
        def validate(cls, **_):
            calls.append(cls.__name__)
            return False, ImportError("FirstFallback unavailable")

    class SecondFallback:
        TRAITS = frozenset([KERNEL_TRAIT.PORTABLE_FALLBACK])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], methods=[METHOD.QQQ], formats={FORMAT.QQQ: 0})

        @classmethod
        def validate(cls, **_):
            calls.append(cls.__name__)
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict([(BACKEND.QQQ_TORCH, InvalidAutoKernel)]),
    )
    monkeypatch.setattr(
        importer,
        "_registry_kernel_classes",
        lambda: [FirstFallback, SecondFallback],
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
    )

    assert selected is SecondFallback
    assert calls == ["FirstFallback", "SecondFallback"]


def test_auto_portable_fallback_reports_every_rejected_reader(monkeypatch):
    """When every portable reader fails, name each rejected candidate."""

    class InvalidAutoKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU])

        @classmethod
        def validate(cls, **_):
            return False, NotImplementedError("AUTO candidate unavailable")

    class FirstFallback:
        TRAITS = frozenset([KERNEL_TRAIT.PORTABLE_FALLBACK])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], methods=[METHOD.QQQ], formats={FORMAT.QQQ: 0})

        @classmethod
        def validate(cls, **_):
            return False, ImportError("first rejected")

    class SecondFallback:
        TRAITS = frozenset([KERNEL_TRAIT.PORTABLE_FALLBACK])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], methods=[METHOD.QQQ], formats={FORMAT.QQQ: 0})

        @classmethod
        def validate(cls, **_):
            return False, ImportError("second rejected")

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict([(BACKEND.QQQ_TORCH, InvalidAutoKernel)]),
    )
    monkeypatch.setattr(
        importer,
        "_registry_kernel_classes",
        lambda: [FirstFallback, SecondFallback],
    )

    with pytest.raises(ValueError) as exc_info:
        select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            device=DEVICE.CPU,
            backend=BACKEND.AUTO,
            format=FORMAT.QQQ,
            quant_method=METHOD.QQQ,
            pack_dtype=torch.int32,
        )

    message = str(exc_info.value)
    assert "No portable fallback passed validation" in message
    assert "FirstFallback" in message
    assert "first rejected" in message
    assert "SecondFallback" in message
    assert "second rejected" in message


def test_auto_portable_fallback_uses_priority_before_registry_order(monkeypatch):
    """A higher-priority eligible reader is validated before lower-priority peers."""

    calls = []

    class InvalidAutoKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU])

        @classmethod
        def validate(cls, **_):
            return False, NotImplementedError("AUTO candidate unavailable")

    class LowerPriorityFallback:
        TRAITS = frozenset([KERNEL_TRAIT.PORTABLE_FALLBACK])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], methods=[METHOD.QQQ], formats={FORMAT.QQQ: 0})

        @classmethod
        def validate(cls, **_):
            calls.append(cls.__name__)
            return True, None

    class HigherPriorityFallback:
        TRAITS = frozenset([KERNEL_TRAIT.PORTABLE_FALLBACK])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], methods=[METHOD.QQQ], formats={FORMAT.QQQ: 10})

        @classmethod
        def validate(cls, **_):
            calls.append(cls.__name__)
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict([(BACKEND.QQQ_TORCH, InvalidAutoKernel)]),
    )
    monkeypatch.setattr(
        importer,
        "_registry_kernel_classes",
        lambda: [LowerPriorityFallback, HigherPriorityFallback],
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
    )

    assert selected is HigherPriorityFallback
    assert calls == ["HigherPriorityFallback"]


def test_sharded_select_accepts_declared_sharded_load(monkeypatch):
    class BareKernel:
        TRAITS = frozenset()
        SUPPORTS = frozenset({KERNEL_FEATURE.SHARDED_LOAD})
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.ALL])

        @classmethod
        def validate(cls, **_):
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict([(BACKEND.QQQ_TORCH, BareKernel)]),
    )

    qlinear_cls = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=torch.device("cpu"),
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
        is_sharded=True,
    )

    assert qlinear_cls is BareKernel


def test_select_quant_linear_validates_each_exact_multi_gpu_target(monkeypatch):
    # Assert CUDA ordinals; a ROCm host maps ``cuda:N`` to the ROCM family.
    monkeypatch.setattr(importer, "IS_ROCM", False)

    calls = []

    class IndexedKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA])

        @classmethod
        def validate(cls, **kwargs):
            calls.append(kwargs["device"])
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict([(BACKEND.QQQ, IndexedKernel)]),
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=[torch.device("cuda:0"), torch.device("cuda:1")],
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
    )

    assert selected is IndexedKernel
    assert calls == [torch.device("cuda:0"), torch.device("cuda:1")]


def test_device_map_preserves_ordinals_and_rejects_mixed_capabilities(monkeypatch, nvidia_runtime):
    monkeypatch.setattr(
        importer.torch.cuda,
        "get_device_capability",
        lambda device=None: (8, 0) if torch.device(device).index == 0 else (9, 0),
    )

    with pytest.raises(ValueError, match="different GPU compute capabilities"):
        normalize_device_device_map(None, {"first": "cuda:0", "second": "cuda:1"})

    monkeypatch.setattr(importer.torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    assert normalize_device_device_map(None, {"first": "cuda:0", "second": "cuda:1"}) == (
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    )


def test_auto_device_map_rejects_mixed_visible_capabilities(monkeypatch, nvidia_runtime):
    monkeypatch.setattr(importer.torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(importer.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        importer.torch.cuda,
        "get_device_capability",
        lambda device=None: (8, 0) if torch.device(device).index == 0 else (9, 0),
    )

    with pytest.raises(ValueError, match=r"cuda:0=8\.0, cuda:1=9\.0"):
        normalize_device_device_map(None, "auto")


@pytest.mark.parametrize("keyword", ["auto", "balanced", "sequential", "balanced_low_0"])
def test_keyword_device_map_falls_back_to_cpu_without_a_visible_device(
    monkeypatch, nvidia_runtime, keyword
):
    """#6165: a CUDA wheel on a GPU-less host must not resolve a keyword to CUDA.

    ``current_accelerator()`` reports the accelerator the wheel was built for
    even when ``device_count()`` is 0. A keyword map is not an explicit device
    request, so it must resolve to CPU instead of selecting a CUDA-only kernel
    and then building a layer-wise map over zero devices.
    """

    monkeypatch.setattr(
        importer.torch.accelerator, "current_accelerator", lambda: torch.device("cuda")
    )
    monkeypatch.setattr(importer.torch.cuda, "device_count", lambda: 0)

    assert normalize_device_device_map(None, keyword) is DEVICE.CPU


def test_explicit_cuda_requests_still_target_cuda_without_a_visible_device(
    monkeypatch, nvidia_runtime
):
    """#6165: only keyword maps fall back; explicit requests keep failing loudly."""

    monkeypatch.setattr(
        importer.torch.accelerator, "current_accelerator", lambda: torch.device("cuda")
    )
    monkeypatch.setattr(importer.torch.cuda, "device_count", lambda: 0)

    assert normalize_device_device_map("cuda", None) == torch.device("cuda")
    assert normalize_device_device_map(None, {"": "cuda:0"}) == torch.device("cuda:0")


def test_expand_selector_device_family_preserves_all_visible_ordinals(monkeypatch):
    monkeypatch.setattr(importer.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(importer.torch.cuda, "get_device_capability", lambda device=None: (8, 0))

    assert expand_selector_device_family(DEVICE.CUDA) == (
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    )


def test_expand_selector_device_family_expands_unindexed_torch_device(monkeypatch):
    monkeypatch.setattr(importer.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(importer.torch.cuda, "get_device_capability", lambda device=None: (8, 0))

    assert expand_selector_device_family(torch.device("cuda")) == (
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    )


def test_selector_device_descriptor_has_consistent_shape():
    assert importer._selector_device_descriptor(DEVICE.ALL) == (
        "family",
        "all",
        None,
        None,
        None,
    )
    assert importer._selector_device_descriptor(torch.device("cpu")) == (
        "torch",
        "cpu",
        "cpu",
        None,
        None,
    )


def test_selector_device_descriptor_uses_rocm_family_for_cuda_device(monkeypatch):
    monkeypatch.setattr(importer, "IS_ROCM", True)
    monkeypatch.setattr(importer, "_device_capability", lambda _device: (9, 0))

    assert importer._selector_device_descriptor(torch.device("cuda:1")) == (
        "torch",
        "rocm",
        "cuda",
        1,
        (9, 0),
    )


@pytest.mark.parametrize("accelerator_type", ["cuda", "xpu"])
def test_integer_device_map_uses_active_accelerator(monkeypatch, accelerator_type):
    monkeypatch.setattr(
        importer.torch.accelerator,
        "current_accelerator",
        lambda: torch.device(accelerator_type),
    )

    assert importer._as_selector_device(2) == torch.device(f"{accelerator_type}:2")
    assert normalize_device_device_map(None, {"layer": 2}) == torch.device(f"{accelerator_type}:2")


def test_integer_device_map_uses_npu_without_torch_npu(monkeypatch):
    class FakeDevice:
        def __init__(self, spec):
            self.spec = spec

    monkeypatch.setattr(
        importer.torch.accelerator,
        "current_accelerator",
        lambda: SimpleNamespace(type="npu"),
    )
    monkeypatch.setattr(importer.torch, "device", FakeDevice)

    assert importer._as_selector_device(2).spec == "npu:2"


def test_rocm_string_preserves_device_family_on_non_rocm_host(monkeypatch):
    monkeypatch.setattr(importer, "IS_ROCM", False)

    assert importer._as_selector_device("rocm") is DEVICE.ROCM
    assert normalize_device_device_map(None, {"": "rocm"}) is DEVICE.ROCM


def test_qqq_rejects_native_kernel_on_rocm(monkeypatch):
    # The Marlin-derived QQQ W4A8 extension is built from CUDA-only inline PTX
    # (cp.async / mma.sync / ldmatrix), which hipify cannot translate, so it
    # cannot be compiled by hipcc for gfx120*.  AUTO therefore selects the
    # portable QQQTorchLinear, and an explicit native placement must fail loudly
    # instead of compiling for ~18 s and then raising on the first forward.
    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.qqq.IS_ROCM", True)

    with pytest.raises(NotImplementedError):
        QQQLinear.validate_device(torch.device("cuda:1"))
    assert DEVICE.ROCM not in QQQLinear.CONSTRAINTS.devices
    assert not QQQLinear.validate_once()[0]


@pytest.mark.parametrize(
    ("has_cuda", "has_xpu", "has_npu", "expected"),
    [
        (False, True, False, DEVICE.XPU),
        (False, False, True, DEVICE.NPU),
    ],
)
def test_public_integer_device_uses_active_accelerator(monkeypatch, has_cuda, has_xpu, has_npu, expected):
    monkeypatch.setattr(model_const, "HAS_CUDA", has_cuda)
    monkeypatch.setattr(model_const, "HAS_XPU", has_xpu)
    monkeypatch.setattr(model_const, "HAS_NPU", has_npu)
    monkeypatch.setattr(model_const, "HAS_MPS", False)

    assert normalize_device_device_map(0, None) is expected

    class ActiveAcceleratorKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[expected])

        @classmethod
        def validate(cls, **_kwargs):
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.QQQ],
        FORMAT.QQQ,
        OrderedDict([(BACKEND.QQQ, ActiveAcceleratorKernel)]),
    )
    assert select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=0,
        backend=BACKEND.AUTO,
        format=FORMAT.QQQ,
        quant_method=METHOD.QQQ,
        pack_dtype=torch.int32,
    ) is ActiveAcceleratorKernel


def test_validation_cache_partitions_capability_and_index(monkeypatch, nvidia_runtime):
    clear_validation_cache()
    capability = {0: (8, 0), 1: (8, 0)}
    monkeypatch.setattr(
        importer.torch.cuda,
        "get_device_capability",
        lambda device=None: capability[torch.device(device).index],
    )
    calls = []

    class DeviceKernel:
        @classmethod
        def validate(cls, **kwargs):
            calls.append(kwargs["device"])
            return True, None

    contract = {"bits": 4, "group_size": 128, "trainable": False}
    validate_quant_linear(DeviceKernel, **contract, device=torch.device("cuda:0"))
    validate_quant_linear(DeviceKernel, **contract, device=torch.device("cuda:0"))
    validate_quant_linear(DeviceKernel, **contract, device=torch.device("cuda:1"))
    capability[0] = (9, 0)
    validate_quant_linear(DeviceKernel, **contract, device=torch.device("cuda:0"))

    assert calls == [
        torch.device("cuda:0"),
        torch.device("cuda:1"),
        torch.device("cuda:0"),
    ]


def test_validation_cache_is_contract_and_device_sensitive():
    clear_validation_cache()
    calls = []

    class ContractKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU])

        @classmethod
        def validate(cls, **kwargs):
            calls.append(kwargs)
            return True, None

    common = {
        "bits": 4,
        "group_size": 128,
        "desc_act": False,
        "sym": True,
        "pack_dtype": torch.int32,
        "dtype": torch.float16,
        "dynamic": None,
        "trainable": False,
        "adapter": None,
    }
    validate_quant_linear(ContractKernel, **common, device=torch.device("cpu"), in_features=128, out_features=256)
    validate_quant_linear(ContractKernel, **common, device=torch.device("cpu"), in_features=128, out_features=256)

    variants = [
        {"device": torch.device("meta")},
        {"in_features": 256},
        {"out_features": 512},
        {"bits": 3},
        {"group_size": 64},
        {"dtype": torch.bfloat16},
        {"pack_dtype": torch.int16},
        {"desc_act": True},
        {"sym": False},
        {"trainable": True},
    ]
    for variant in variants:
        contract = dict(common, device=torch.device("cpu"), in_features=128, out_features=256)
        contract.update(variant)
        validate_quant_linear(ContractKernel, **contract)

    assert len(calls) == 1 + len(variants)


def test_allow_marlin_false_filters_auto_and_rejects_explicit(monkeypatch):
    class MarlinKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], backends=[BACKEND.MARLIN])

        @classmethod
        def validate(cls, **_kwargs):
            return True, None

    class FallbackKernel:
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU], backends=[BACKEND.GPTQ_TORCH])

        @classmethod
        def validate(cls, **_kwargs):
            return True, None

    monkeypatch.setitem(
        AUTO_BACKEND_KERNEL_MAPPING[METHOD.GPTQ],
        FORMAT.GPTQ,
        OrderedDict(
            [
                (BACKEND.MARLIN, MarlinKernel),
                (BACKEND.GPTQ_TORCH, FallbackKernel),
            ]
        ),
    )

    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=torch.device("cpu"),
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        allow_marlin=False,
    )
    assert selected is FallbackKernel

    with pytest.raises(ValueError, match="allow_marlin=False"):
        select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            device=torch.device("cpu"),
            backend=BACKEND.MARLIN,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            pack_dtype=torch.int32,
            allow_marlin=False,
        )


# ---------------------------------------------------------------------------
# CPU int4pack group-size contract (#4054 item 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [16, -1])
def test_torch_fused_cpu_rejects_group_size_the_int4pack_op_cannot_consume(group_size):
    """``aten::_weight_int4pack_mm_for_cpu`` only accepts 32/64/128/256.

    A per-channel checkpoint (group_size -1) resolves to ``in_features``, which
    is 896 for Qwen2.5-0.5B; the old declaration let AUTO select this kernel and
    the first forward raised ``expect qGroupSize to be ... got 896``.
    """
    clear_validation_cache()

    ok, err = validate_quant_linear(
        TorchFusedLinear,
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        in_features=896,
        device=DEVICE.CPU,
    )

    assert not ok
    assert "CPU int4pack" in str(err)
    assert "896" in str(err) or "16" in str(err)


def test_torch_fused_cpu_keeps_xpu_and_resolved_per_channel_group_sizes():
    clear_validation_cache()

    ok, _ = validate_quant_linear(
        TorchFusedLinear,
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        in_features=128,
        device=DEVICE.XPU,
    )
    assert ok

    # A per-channel group that resolves to a size the op accepts stays valid.
    ok, _ = validate_quant_linear(
        TorchFusedLinear,
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        in_features=128,
        device=DEVICE.CPU,
    )
    assert ok


def test_torch_fused_awq_inherits_the_cpu_group_size_gate():
    clear_validation_cache()

    ok, err = validate_quant_linear(
        TorchFusedAwqLinear,
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        in_features=896,
        device=DEVICE.CPU,
    )

    assert not ok
    assert "CPU int4pack" in str(err)


def test_cpu_auto_does_not_select_torch_fused_for_group_size_16():
    clear_validation_cache()

    selected = select_quant_linear(
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )

    assert selected is not TorchFusedLinear
    ok, err = validate_quant_linear(
        selected,
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        in_features=896,
        device=DEVICE.CPU,
    )
    assert ok, err


# ---------------------------------------------------------------------------
# CPU-offload device maps (#4054 item 6)
# ---------------------------------------------------------------------------


class _CudaOnlyPostInitKernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([])
    from types import SimpleNamespace
    CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA], backends=[BACKEND.MARLIN])

    @classmethod
    def validate(cls, **_):
        return True, None


class _CudaOffloadSafeKernel(_CudaOnlyPostInitKernel):
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.CPU_OFFLOAD])
    from types import SimpleNamespace
    CONSTRAINTS = _CudaOnlyPostInitKernel.CONSTRAINTS


class _PortableAutoKernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.TRAINING])
    from types import SimpleNamespace
    CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CPU, DEVICE.CUDA], backends=[BACKEND.GPTQ_TORCH])

    @classmethod
    def validate(cls, **_):
        return True, None


def _select_auto_cuda(**kwargs):
    return select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.GPTQ,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.float16,
        **kwargs,
    )


@pytest.mark.usefixtures("nvidia_runtime")
def test_auto_cpu_offload_skips_a_cuda_only_post_init(monkeypatch):
    _install_auto_candidates(
        monkeypatch,
        METHOD.GPTQ,
        FORMAT.GPTQ,
        [
            (BACKEND.MARLIN, _CudaOnlyPostInitKernel),
            (BACKEND.GPTQ_TORCH, _PortableAutoKernel),
        ],
    )

    assert _select_auto_cuda() is _CudaOnlyPostInitKernel
    assert _select_auto_cuda(cpu_offload=True) is _PortableAutoKernel


@pytest.mark.usefixtures("nvidia_runtime")
def test_auto_cpu_offload_accepts_a_declared_post_init_safe_cuda_kernel(monkeypatch):
    _install_auto_candidates(
        monkeypatch,
        METHOD.GPTQ,
        FORMAT.GPTQ,
        [
            (BACKEND.MARLIN, _CudaOffloadSafeKernel),
            (BACKEND.GPTQ_TORCH, _PortableAutoKernel),
        ],
    )

    assert _select_auto_cuda(cpu_offload=True) is _CudaOffloadSafeKernel


@pytest.mark.usefixtures("nvidia_runtime")
def test_explicit_cuda_only_backend_rejects_a_cpu_offload_map(monkeypatch):
    monkeypatch.setattr(
        importer,
        "get_kernel_for_backend",
        lambda *args, **kwargs: _CudaOnlyPostInitKernel,
    )

    with pytest.raises(ValueError, match="cannot run `post_init`"):
        select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            device=DEVICE.CUDA,
            backend=BACKEND.MARLIN,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            pack_dtype=torch.float16,
            cpu_offload=True,
        )


def test_explicit_backend_passes_the_adapter_to_validation(monkeypatch):
    monkeypatch.setattr(
        importer, "get_kernel_for_backend", lambda *args, **kwargs: TorchLinear
    )

    with pytest.raises(ValueError, match="does not support adapter"):
        select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            device=DEVICE.CPU,
            backend=BACKEND.GPTQ_TORCH,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            pack_dtype=torch.int32,
            adapter=Adapter(),
        )


def test_exllamav2_auto_priority_demotes_dense_non_fp16_fallback():
    """#4213: AUTO must not rank ExLlamaV2's dense BF16/FP32 fallback first."""
    fmt = FORMAT.GPTQ
    assert ExllamaV2Linear.auto_select_priority(fmt, torch.float16) == 80
    assert ExllamaV2Linear.auto_select_priority(fmt, torch.bfloat16) < 80
    assert ExllamaV2Linear.auto_select_priority(fmt, torch.float32) < 80
    # Native kernels keep their declared rank.
    assert TorchLinear.auto_select_priority(fmt, torch.bfloat16) == 20
    # The dense fallback stays reachable through an explicit backend.
    assert ExllamaV2Linear.supports_dtype(torch.bfloat16)
    assert ExllamaV2Linear.supports_dtype(torch.float32)


def test_awq_exllamav2_auto_priority_demotes_dense_non_fp16_fallback():
    """#5732: AUTO must rank the native-BF16 AWQ GEMM above the dense fallback.

    ``ext_awq.cpp`` has a native quantized GEMM only for FP16 activations.
    BF16/FP32 inputs rebuild the dense weight per forward, so AUTO must not
    prefer ``AwqExllamaV2Linear`` over ``AwqGEMMLinear`` (native BF16 kernel)
    for BF16.
    """

    fmt = FORMAT.GEMM
    assert AwqExllamaV2Linear.auto_select_priority(fmt, torch.float16) == 80
    assert AwqExllamaV2Linear.auto_select_priority(fmt, torch.bfloat16) < 80
    assert AwqExllamaV2Linear.auto_select_priority(fmt, torch.float32) < 80
    assert AwqGEMMLinear.supports_dtype(torch.bfloat16)
    assert AwqGEMMLinear.auto_select_priority(fmt, torch.bfloat16) > (
        AwqExllamaV2Linear.auto_select_priority(fmt, torch.bfloat16)
    )
    # ``AwqGEMMLinear`` has no FP32 kernel, but its declared rank still
    # documents that the dense fallback is last.
    assert AwqGEMMLinear.auto_select_priority(fmt, torch.float32) > (
        AwqExllamaV2Linear.auto_select_priority(fmt, torch.float32)
    )
    # FP16 still prefers the ExLlamaV2 kernel.
    assert AwqExllamaV2Linear.auto_select_priority(fmt, torch.float16) > (
        AwqGEMMLinear.auto_select_priority(fmt, torch.float16)
    )
    # The dense fallback stays reachable through an explicit backend.
    assert AwqExllamaV2Linear.supports_dtype(torch.bfloat16)
    assert AwqExllamaV2Linear.supports_dtype(torch.float32)


class _DenseFallbackKernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([])
    from types import SimpleNamespace
    CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA], backends=[BACKEND.GPTQ_EXLLAMA_V2], formats={FORMAT.GPTQ: 80})

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        return 1 if dtype == torch.bfloat16 else cls.CONSTRAINTS.formats[fmt]

    @classmethod
    def validate(cls, **_):
        return True, None


class _NativeBf16Kernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([])
    from types import SimpleNamespace
    CONSTRAINTS = SimpleNamespace(devices=[DEVICE.CUDA], backends=[BACKEND.MARLIN], formats={FORMAT.GPTQ: 40})

    @classmethod
    def validate(cls, **_):
        return True, None


@pytest.mark.usefixtures("nvidia_runtime")
def test_auto_reranks_candidates_for_the_requested_dtype(monkeypatch):
    """The dtype-aware rank reorders AUTO without dropping a candidate."""
    _install_auto_candidates(
        monkeypatch,
        METHOD.GPTQ,
        FORMAT.GPTQ,
        [(BACKEND.GPTQ_EXLLAMA_V2, _DenseFallbackKernel), (BACKEND.MARLIN, _NativeBf16Kernel)],
    )

    def _order(dtype):
        return select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=False,
            device=DEVICE.CUDA,
            backend=BACKEND.AUTO,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            pack_dtype=torch.int32,
            dtype=dtype,
            multi_select=True,
        )

    assert _order(torch.float16) == [_DenseFallbackKernel, _NativeBf16Kernel]
    assert _order(torch.bfloat16) == [_NativeBf16Kernel, _DenseFallbackKernel]
    # No dtype constraint keeps the declared order.
    assert _order(None) == [_DenseFallbackKernel, _NativeBf16Kernel]


@pytest.mark.skipif(not HAS_CUDA or IS_ROCM, reason="needs NVIDIA CUDA kernels")
def test_auto_bf16_prefers_a_native_kernel_over_exllamav2_dense_fallback():
    """Regression for #4213: the real AUTO order must not pick the fallback."""
    ok, _ = ExllamaV2Linear.cached_validate_once()
    if not ok:
        pytest.skip("ExLlamaV2 runtime unavailable")

    def _candidates(dtype):
        return select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=False,
            device=torch.device("cuda:0"),
            backend=BACKEND.AUTO,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            pack_dtype=torch.int32,
            dtype=dtype,
            multi_select=True,
        )

    # Marlin takes priority for both activation dtypes.
    for dtype in (torch.bfloat16, torch.float16):
        candidates = _candidates(dtype)
        assert candidates[0] is MarlinLinear
        assert ExllamaV2Linear in candidates


def test_cuda_auto_select_prioritizes_vptq_cuda_over_torch(monkeypatch, nvidia_runtime):
    """AUTO must load a VPTQ checkpoint on the fused kernel, not the reference.

    Both VPTQ kernels declare ``FORMAT.VPTQ``; the selector's stable sort keeps
    the registry order for equal ranks, which lists the portable kernel first.
    On an NVIDIA host with the extension available the native kernel must win,
    and on ROCm the native kernel's ``validate_once`` must send AUTO back to the
    portable one (issue #4591).
    """

    from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
    from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear

    assert VPTQCudaLinear.auto_select_priority(FORMAT.VPTQ) > VPTQLinear.auto_select_priority(FORMAT.VPTQ)
    _force_auto_candidates_valid(monkeypatch, METHOD.VPTQ, FORMAT.VPTQ)

    selected = select_quant_linear(
        bits=2,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CUDA,
        backend=BACKEND.AUTO,
        format=FORMAT.VPTQ,
        quant_method=METHOD.VPTQ,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert selected is VPTQCudaLinear

    monkeypatch.setattr(VPTQCudaLinear, "validate_device", classmethod(lambda cls, _device: None))
    monkeypatch.setattr(importer, "IS_ROCM", True)
    monkeypatch.setattr(model_const, "IS_ROCM", True)
    monkeypatch.setattr(
        VPTQCudaLinear,
        "cached_validate_once",
        classmethod(lambda cls: (False, NotImplementedError("VPTQ_CUDA is not available on ROCm"))),
    )
    clear_validation_cache()
    try:
        selected = select_quant_linear(
            bits=2,
            group_size=-1,
            desc_act=False,
            sym=True,
            device=DEVICE.ROCM,
            backend=BACKEND.AUTO,
            format=FORMAT.VPTQ,
            quant_method=METHOD.VPTQ,
            pack_dtype=torch.int32,
            dtype=torch.float16,
        )
    finally:
        clear_validation_cache()

    assert selected is VPTQLinear


def test_cuda_auto_select_keeps_vptq_torch_when_the_native_probe_fails(monkeypatch, nvidia_runtime):
    """A failed native build must fall back instead of failing the load."""

    from gptqmodel.nn_modules.qlinear import vptq_cuda as vptq_cuda_module
    from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
    from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear

    monkeypatch.setattr(vptq_cuda_module, "vptq_cuda_runtime_available", lambda: False)
    monkeypatch.setattr(
        vptq_cuda_module,
        "vptq_cuda_runtime_error",
        lambda: "VPTQ CUDA requires an NVIDIA CUDA device: its torch.ops extension is built from CUDA sources.",
    )
    VPTQCudaLinear.cached_validate_once.cache_clear()
    clear_validation_cache()
    try:
        selected = select_quant_linear(
            bits=2,
            group_size=-1,
            desc_act=False,
            sym=True,
            device=DEVICE.CUDA,
            backend=BACKEND.AUTO,
            format=FORMAT.VPTQ,
            quant_method=METHOD.VPTQ,
            pack_dtype=torch.int32,
            dtype=torch.float16,
        )
    finally:
        VPTQCudaLinear.cached_validate_once.cache_clear()
        clear_validation_cache()

    assert selected is VPTQLinear



def test_gptqmodel_placement_normalization_uses_execution_devices(monkeypatch, nvidia_runtime):
    """GPT-QModel paths normalize a Placement: offloaded targets select on their execution device."""

    from gptqmodel.weight_loader import Placement

    monkeypatch.setattr(importer.torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    assert normalize_device_placement(None, Placement({"": "cuda:0", "lm_head": "cpu>cuda:0"})) == torch.device("cuda:0")
    assert normalize_device_placement(None, {"a": "cuda:0", "b": "cuda:1"}) == (
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    )
    assert normalize_device_placement(None, "cpu") == torch.device("cpu")
    assert normalize_device_placement(None, Placement.budget({"cpu": "1GiB"})) == torch.device("cpu")


def test_auto_placement_without_a_visible_device_falls_back_to_cpu(monkeypatch, nvidia_runtime):
    """#6165 for the ``accel:auto`` policy: no visible accelerator means CPU kernels."""

    monkeypatch.setattr(importer.torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(importer.torch.cuda, "device_count", lambda: 0)

    assert normalize_device_placement(None, "accel") is DEVICE.CPU


def test_mlx_auto_selection_honors_model_dtype(monkeypatch):
    """MLX AUTO must not commit to a holder that rejects the model dtype."""

    import sys
    from types import ModuleType

    from gptqmodel.models import loader
    from gptqmodel.nn_modules.qlinear.mlx import GPTQMarlinMlxQuantLinear

    mlx_lm = ModuleType("mlx_lm")
    mlx_lm_utils = ModuleType("mlx_lm.utils")
    mlx_lm_utils._get_classes = lambda _config: (object, object)
    mlx_lm.utils = mlx_lm_utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", mlx_lm_utils)

    # Keep this policy regression runnable on non-Apple CI. The real selector
    # still performs its dtype check; only the host/runtime availability gates
    # are replaced with the conditions present on supported Metal hardware.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        GPTQMarlinMlxQuantLinear,
        "cached_validate_once",
        classmethod(lambda cls: (True, None)),
    )

    qcfg = SimpleNamespace(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dynamic=None,
        rotation=None,
    )

    def select(dtype):
        config = SimpleNamespace(
            dtype=dtype,
            to_dict=lambda: {"model_type": "qwen3_5"},
        )
        return loader._auto_select_mlx_backend(
            BACKEND.AUTO,
            DEVICE.MPS,
            config,
            qcfg,
            METHOD.GPTQ,
            FORMAT.MARLIN,
            None,
        )

    clear_validation_cache()
    try:
        assert select(torch.float16) is BACKEND.MLX
        assert select(torch.bfloat16) is BACKEND.AUTO
    finally:
        clear_validation_cache()


def test_integer_device_validates_only_requested_marlin_gpu(monkeypatch, nvidia_runtime):
    from gptqmodel import GPTQModel

    monkeypatch.setattr(model_const, "HAS_CUDA", True)
    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: "cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.marlin.IS_ROCM", False)
    monkeypatch.setattr("gptqmodel.utils.marlin.IS_ROCM", False)
    monkeypatch.setattr(MarlinLinear, "cached_validate_once", lambda: (True, None))

    def capability(device):
        ordinal = device if isinstance(device, int) else device.index
        return (8, 0) if ordinal == 1 else (7, 5)

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)

    assert GPTQModel.compatibility("llama", device="cuda:1", backend=BACKEND.MARLIN).kernel is MarlinLinear
    assert GPTQModel.compatibility("llama", device=1, backend=BACKEND.MARLIN).kernel is MarlinLinear
