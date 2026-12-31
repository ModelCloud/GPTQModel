# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""CPU/GPU coverage for the stable `hf_` packing/repacking APIs.

These entry points are the external contract used by transformers/optimum,
auto-round and other integrators, so the tests assert:

1. feasibility probing accepts valid contracts and rejects unsupported ones
2. best-format probing returns a feasible format for the target device
3. layer packing matches the internal `pack_original`/`pack_block` paths,
   including synthesized symmetric zero points and asymmetric zero points
4. repacking copies packed state between kernels that share a layout and
   rejects unsupported targets
5. GPU packing/repacking (`pack_impl="gpu"`, Marlin, ExllamaV2) matches the
   CPU reference path when CUDA is available
"""

import contextlib

import pytest
import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_TRAIT
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import FORMAT, METHOD, QuantizeConfig
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.model import (
    convert_gptq_v1_to_v2_format_module,
    convert_gptq_v2_to_v1_format_module,
)
from gptqmodel.utils.packing import (
    hf_check_best_packing_format,
    hf_check_packing_feasibility,
    hf_pack_layer,
    hf_post_init,
    hf_repack_layer,
)
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = [pytest.mark.cpu]


def _make_inputs(bits: int, in_features: int = 128, out_features: int = 64, group_size: int = 32):
    torch.manual_seed(1000 + bits)
    linear = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.1)

    groups = in_features // group_size
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size
    scales = torch.rand(out_features, groups, dtype=torch.float32) * 0.05 + 1e-3
    zeros = torch.randint(0, 1 << bits, (out_features, groups), dtype=torch.int32)
    return linear, scales, zeros, g_idx


def _make_gptq_module(
    bits: int = 4,
    group_size: int = 32,
    sym: bool = False,
    in_features: int = 128,
    out_features: int = 64,
) -> TorchLinear:
    return TorchLinear(
        bits=bits,
        group_size=group_size,
        sym=sym,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        pack_dtype=torch.int32,
        backend=BACKEND.GPTQ_TORCH,
        bias=False,
    )


def _make_awq_module(
    bits: int = 4,
    group_size: int = 32,
    sym: bool = False,
    in_features: int = 128,
    out_features: int = 64,
) -> AwqTorchLinear:
    return AwqTorchLinear(
        bits=bits,
        group_size=group_size,
        sym=sym,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        pack_dtype=torch.int32,
        backend=BACKEND.AWQ_TORCH,
        bias=False,
        register_buffers=True,
    )


def _packed_tensors(module: BaseQuantLinear):
    return {
        key: getattr(module, key)
        for key in ("qweight", "qzeros", "scales", "g_idx")
        if getattr(module, key, None) is not None
    }


def _assert_packed_equal(left: BaseQuantLinear, right: BaseQuantLinear):
    left_state = _packed_tensors(left)
    right_state = _packed_tensors(right)
    assert left_state.keys() == right_state.keys()
    for key, value in left_state.items():
        assert torch.equal(value, right_state[key]), f"packed buffer `{key}` differs"


def _torch_aten_available() -> bool:
    ok, _ = TorchAtenLinear.validate(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=64,
        pack_dtype=torch.int32,
        device=DEVICE.CPU,
    )
    return bool(ok)


def test_feasibility_accepts_supported_cpu_kernel():
    assert hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.GPTQ_TORCH, device=DEVICE.CPU
    )


def test_feasibility_rejects_cuda_only_kernel_on_cpu():
    assert not hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.MARLIN, device=DEVICE.CPU
    )
    # Marlin is a repack target, but not on CPU.
    assert not hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.MARLIN, device=DEVICE.CPU, repack=True
    )


def test_hf_apis_accept_the_same_legacy_aliases_as_quantize_config():
    """The stable probes must not reject aliases ``QuantizeConfig`` accepts (#9594)."""
    from gptqmodel.utils.importer import hf_select_quant_linear_v2

    # ``paroquant`` is the pre-#4733 spelling that ``QuantizeConfig`` still
    # normalizes for old checkpoints.
    assert QuantizeConfig(bits=4, group_size=128, format="paroquant").format is FORMAT.PARO
    assert hf_check_packing_feasibility(
        4, 128, False, True, format="paroquant", quant_method="paro", device=DEVICE.CPU
    )
    selected = hf_select_quant_linear_v2(
        4, 128, False, True, format="paroquant", quant_method="paroquant", device_map="cpu"
    )
    assert FORMAT.PARO in selected.CONSTRAINTS.formats

    # ``marlin``/``bitblas`` name a GPTQ storage layout, not a quant method.
    assert hf_check_packing_feasibility(
        4, 32, False, True, format="gptq", quant_method="marlin", device=DEVICE.CPU
    ) == hf_check_packing_feasibility(
        4, 32, False, True, format="gptq", quant_method="gptq", device=DEVICE.CPU
    )


def test_hf_public_apis_accept_legacy_method_qualified_backend_strings(monkeypatch):
    """The stable ``hf_`` APIs keep accepting the pre-refactor kernel names."""
    from gptqmodel.nn_modules.qlinear.machete import MacheteLinear
    from gptqmodel.nn_modules.qlinear.machete_awq import AwqMacheteLinear
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear
    from gptqmodel.nn_modules.qlinear.swordfish import AwqSwordfishLinear, SwordfishLinear
    from gptqmodel.utils.importer import hf_select_quant_linear_v2

    for kernel_cls in (
        MarlinLinear,
        AwqMarlinLinear,
        MacheteLinear,
        AwqMacheteLinear,
        SwordfishLinear,
        AwqSwordfishLinear,
    ):
        monkeypatch.setattr(
            kernel_cls,
            "cached_validate_once",
            classmethod(lambda cls: (True, None)),
        )
        monkeypatch.setattr(
            kernel_cls,
            "validate_device",
            classmethod(lambda cls, _device: None),
        )

    cases = (
        ("gptq_marlin", "awq_marlin", MarlinLinear, AwqMarlinLinear),
        ("gptq_machete", "awq_machete", MacheteLinear, AwqMacheteLinear),
        ("gptq_swordfish", "awq_swordfish", SwordfishLinear, AwqSwordfishLinear),
    )
    for gptq_legacy, awq_legacy, gptq_kernel, awq_kernel in cases:
        gptq_cls = hf_select_quant_linear_v2(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            backend=gptq_legacy,
            pack=False,
            in_features=128,
            out_features=128,
        )
        awq_cls = hf_select_quant_linear_v2(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=False,
            format=FORMAT.GEMM,
            quant_method=METHOD.AWQ,
            backend=awq_legacy,
            pack=False,
            in_features=128,
            out_features=128,
        )

        assert gptq_cls is gptq_kernel
        assert awq_cls is awq_kernel

        # Feasibility probing resolves the same legacy strings to the shared
        # backend instead of reporting an unknown backend.
        assert hf_check_packing_feasibility(
            4, 128, False, True, quant_method=METHOD.GPTQ,
            backend=gptq_legacy, device=DEVICE.CPU, repack=True,
        )
        assert hf_check_packing_feasibility(
            4, 128, False, False, format=FORMAT.GEMM, quant_method=METHOD.AWQ,
            backend=awq_legacy, device=DEVICE.CPU, repack=True,
        )


def test_hf_bridges_forward_one_select_contract(monkeypatch):
    """v1 and v2 share one selector body; only v2 reads ``dtype``/``meta["pack_dtype"]``.

    Record (without replacing) each bridge's ``select_quant_linear`` call. For
    the same GPTQ request both must forward the identical contract; v1 keeps
    int32 words despite the meta and only sees the CPU AUTO default dtype
    (#6169). Each keeps its own bad-format error text.
    """

    from gptqmodel.utils import importer

    calls = []
    real_select = importer.select_quant_linear
    monkeypatch.setattr(importer, "select_quant_linear", lambda **kw: calls.append(kw) or real_select(**kw))
    common = {"bits": 4, "group_size": 128, "desc_act": False, "sym": True, "pack": False,
              "device_map": "cpu", "in_features": 256, "out_features": 256}
    gptq = {"format": "gptq", "quant_method": "gptq"}
    int16_meta = {"pack_dtype": "int16"}
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        v1 = importer.hf_select_quant_linear(checkpoint_format="GPTQ", meta=int16_meta, **common)
        v2 = importer.hf_select_quant_linear_v2(**gptq, **common)
        with contextlib.suppress(NotImplementedError, ValueError):  # only the contract matters
            importer.hf_select_quant_linear_v2(**gptq, dtype="float16", meta=int16_meta, **common)
    finally:
        torch.set_default_dtype(previous_dtype)

    assert v1 is v2
    assert calls[0] == calls[1]
    assert (calls[0]["format"], calls[0]["pack_dtype"], calls[0]["dtype"]) == (
        FORMAT.GPTQ, torch.int32, torch.bfloat16
    )
    assert (calls[2]["pack_dtype"], calls[2]["dtype"]) == (torch.int16, torch.float16)
    with pytest.raises(ValueError, match="'bogus' is not a valid FORMAT"):
        importer.hf_select_quant_linear(checkpoint_format="bogus", **common)
    with pytest.raises(ValueError, match="Unknown quantization format: `bogus`"):
        importer.hf_select_quant_linear_v2(format="bogus", quant_method="gptq", **common)


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_hf_bridge_forwards_in_features_to_kernel_validation(monkeypatch, bridge):
    """The bridge must validate a caller-supplied width instead of guessing (#6149).

    Transformers/Optimum select one kernel class before they build any layer, so
    the caller has to pass the width it is about to construct. Without it,
    the bridge cannot prove Marlin's ``in_features % group_size == 0`` contract
    (SmolLM2 hidden 576 with ``group_size=128``), so it returns a per-layer
    dispatcher: the AUTO kernel for a complete group and the auto-padding
    kernel for a partial group (#6336). With an explicit width, Marlin is
    skipped for the partial-group layers and kept for the divisible ones.
    """

    # A two-kernel AUTO registry keeps the ordering deterministic on any host:
    # Marlin outranks the portable Torch kernel, and its real ``validate`` (the
    # in_features/group_size contract) still runs.
    from dataclasses import replace

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils import importer
    monkeypatch.setattr(MarlinLinear, "CONSTRAINTS", replace(MarlinLinear.CONSTRAINTS, devices=[DEVICE.ALL]))
    monkeypatch.setattr(
        MarlinLinear, "cached_validate_once", classmethod(lambda cls: (True, None))
    )
    monkeypatch.setattr(
        MarlinLinear, "validate_device", classmethod(lambda cls, _device: None)
    )
    monkeypatch.setattr(
        importer,
        "AUTO_BACKEND_KERNEL_MAPPING",
        {METHOD.GPTQ: {FORMAT.GPTQ: {BACKEND.MARLIN: MarlinLinear, BACKEND.GPTQ_TORCH: TorchLinear}}},
        raising=False,
    )
    # Record the width each validation actually receives: the bridge must
    # forward the caller's ``in_features`` rather than dropping it.
    validated_widths = []
    real_validate = MarlinLinear.validate.__func__

    def recording_validate(cls, **kwargs):
        validated_widths.append(kwargs.get("in_features"))
        return real_validate(cls, **kwargs)

    monkeypatch.setattr(MarlinLinear, "validate", classmethod(recording_validate))
    importer.clear_validation_cache()

    def select(**extra):
        if bridge == "v1":
            return importer.hf_select_quant_linear(
                bits=4,
                group_size=128,
                desc_act=False,
                sym=True,
                checkpoint_format="gptq",
                device_map={"": "cuda:0"},
                pack=False,
                **extra,
            )
        return importer.hf_select_quant_linear_v2(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            format="gptq",
            quant_method="gptq",
            device_map={"": "cuda:0"},
            pack=False,
            **extra,
        )

    # Shape-blind selection is safe per layer: the aligned width keeps Marlin,
    # the partial group is built with the auto-padding kernel.
    shape_blind = select()
    assert shape_blind.kernel_for_width(896) is MarlinLinear
    assert shape_blind.kernel_for_width(576) is TorchLinear
    assert select(in_features=896) is MarlinLinear
    assert select(in_features=576) is not MarlinLinear
    assert 896 in validated_widths
    assert 576 in validated_widths


@pytest.mark.parametrize("bridge", ["v1", "v2"])
@pytest.mark.parametrize(
    ("backend", "kernel_name"),
    [("marlin", "MarlinLinear"), ("exllama_v2", "ExllamaV2Linear")],
)
def test_hf_bridge_packs_with_a_packable_kernel_for_an_inference_backend_6191(
    monkeypatch, bridge, backend, kernel_name
):
    """#6191: the HF bridge must not pack with an inference-only kernel.

    Transformers/Optimum expose one ``backend`` field for both the packing
    call and the saved ``quantization_config``. Marlin and ExLlamaV2 consume
    already-packed tensors and have no pack API, so forwarding the request to
    ``pack=True`` raised only after the whole calibration had finished. The
    bridge must pack with a kernel that can pack, while ``pack=False`` still
    selects the requested kernel for inference.
    """

    from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils import importer
    from gptqmodel.utils.importer import _supports_pack_api

    kernels = {"MarlinLinear": MarlinLinear, "ExllamaV2Linear": ExllamaV2Linear}
    inference_kernel = kernels[kernel_name]

    # These kernels are CUDA-only; make them selectable on this CPU test host.
    for kernel_cls in kernels.values():
        from dataclasses import replace
        monkeypatch.setattr(kernel_cls, "CONSTRAINTS", replace(kernel_cls.CONSTRAINTS, devices=[DEVICE.ALL]))
        monkeypatch.setattr(
            kernel_cls, "cached_validate_once", classmethod(lambda cls: (True, None))
        )
        monkeypatch.setattr(
            kernel_cls, "validate_device", classmethod(lambda cls, _device: None)
        )
    importer.clear_validation_cache()

    warnings = []
    monkeypatch.setattr(
        importer.log,
        "warning",
        lambda message, *args, **kwargs: warnings.append(
            message % args if args else message
        ),
    )

    def select(pack):
        # #6149: a shape-blind call refuses a grouped inference kernel, so
        # supply a width that satisfies ``in_features % group_size == 0``.
        # The #6191 contract under test is the pack-vs-inference backend split.
        if bridge == "v1":
            return importer.hf_select_quant_linear(
                bits=4,
                group_size=128,
                desc_act=False,
                sym=True,
                checkpoint_format="gptq_v2",
                device_map={"": "cpu"},
                backend=backend,
                in_features=128,
                out_features=128,
                pack=pack,
            )
        return importer.hf_select_quant_linear_v2(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            format=FORMAT.GPTQ_V2,
            quant_method=METHOD.GPTQ,
            device_map={"": "cpu"},
            backend=backend,
            in_features=128,
            out_features=128,
            pack=pack,
        )

    # The requested backend still wins for inference/loading.
    assert select(pack=False) is inference_kernel

    # Packing uses a kernel with a pack API instead of raising after calibration.
    packing_kernel = select(pack=True)

    assert packing_kernel is not inference_kernel
    assert _supports_pack_api(packing_kernel)
    assert len(warnings) == 1
    assert "cannot pack" in warnings[0]


def test_hf_bridge_rejects_an_inference_backend_that_cannot_serve_the_contract_6191(
    monkeypatch,
):
    """An unsatisfiable explicit backend still fails clearly, not silently.

    Falling back to the method default for packing is only safe when the
    requested backend can actually serve the contract on reload. Marlin has no
    3-bit kernel, so ``backend="marlin"`` must raise before calibration instead
    of packing a checkpoint the saved config cannot load.
    """

    from dataclasses import replace

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils import importer
    monkeypatch.setattr(MarlinLinear, "CONSTRAINTS", replace(MarlinLinear.CONSTRAINTS, devices=[DEVICE.ALL]))
    monkeypatch.setattr(
        MarlinLinear, "cached_validate_once", classmethod(lambda cls: (True, None))
    )
    monkeypatch.setattr(
        MarlinLinear, "validate_device", classmethod(lambda cls, _device: None)
    )
    importer.clear_validation_cache()

    with pytest.raises(ValueError, match="only supports"):
        importer.hf_select_quant_linear_v2(
            bits=3,
            group_size=128,
            desc_act=False,
            sym=True,
            format=FORMAT.GPTQ_V2,
            quant_method=METHOD.GPTQ,
            device_map={"": "cpu"},
            backend="marlin",
            pack=True,
        )


@pytest.mark.parametrize("format_value", ["llm-awq", "LLM-AWQ", "Llm-AwQ", FORMAT.LLM_AWQ])
def test_hf_select_quant_linear_v2_llm_awq_format_is_case_insensitive(format_value):
    """The normalized ``format`` must also drive the LLM_AWQ int16 pack override.

    ``hf_select_quant_linear_v2`` accepts case-insensitive format strings, but
    the LLM_AWQ override compared the raw argument, so an uppercase spelling
    fell through to the int32 default and failed the kernel's pack-dtype
    validation (#5352).
    """
    from gptqmodel.nn_modules.qlinear.gemv_fast_awq import LLMAwqTorchLinear
    from gptqmodel.utils.importer import hf_select_quant_linear_v2

    kernel = hf_select_quant_linear_v2(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        format=format_value,
        quant_method="awq",
        dtype=torch.float16,
        pack=False,
        device_map={"": "cpu"},
        backend="awq_torch",
        in_features=128,
        out_features=128,
    )

    assert kernel is LLMAwqTorchLinear


def test_feasibility_repack_targets_include_plain_gptq_kernels():
    assert hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.GPTQ_TORCH, device=DEVICE.CPU, repack=True
    )


def test_feasibility_rejects_repack_only_int8_kernel_for_raw_packing():
    assert not hf_check_packing_feasibility(
        8, 32, False, True, backend=BACKEND.GPTQ_TORCH_INT8, device=DEVICE.CPU
    )
    assert hf_check_packing_feasibility(
        8, 32, False, True, backend=BACKEND.GPTQ_TORCH_INT8, device=DEVICE.CPU, repack=True
    )
    assert not hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.GPTQ_TORCH_INT8, device=DEVICE.CPU, repack=True
    )


def test_feasibility_rejects_repack_only_awq_int8_kernel_for_raw_packing():
    assert not hf_check_packing_feasibility(
        4,
        32,
        False,
        True,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        backend=BACKEND.AWQ_TORCH_INT8,
        device=DEVICE.CPU,
    )
    assert not hf_check_packing_feasibility(
        4,
        32,
        False,
        True,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        backend=BACKEND.AWQ_TORCH_INT8,
        device=DEVICE.CPU,
        repack=True,
    )


def test_feasibility_rejects_unsupported_group_size():
    assert not hf_check_packing_feasibility(
        4, 7, False, True, backend=BACKEND.GPTQ_TORCH, device=DEVICE.CPU
    )


def test_feasibility_checks_layer_shape_when_provided():
    # AwqTorchLinear requires out_features % 8 == 0.
    assert not hf_check_packing_feasibility(
        4,
        32,
        False,
        True,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        backend=BACKEND.AWQ_TORCH,
        device=DEVICE.CPU,
        out_features=60,
    )
    assert hf_check_packing_feasibility(
        4,
        32,
        False,
        True,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        backend=BACKEND.AWQ_TORCH,
        device=DEVICE.CPU,
        out_features=64,
    )


def test_feasibility_raises_for_unknown_backend():
    # An unknown backend string is a caller error, not an infeasible contract.
    with pytest.raises(ValueError):
        hf_check_packing_feasibility(
            4, 32, False, True, backend="not_a_real_backend", device=DEVICE.CPU
        )


def test_best_format_is_feasible_on_cpu():
    best = hf_check_best_packing_format(4, 32, False, True, device=DEVICE.CPU)
    assert best == FORMAT.GPTQ
    assert hf_check_packing_feasibility(
        4, 32, False, True, format=best, device=DEVICE.CPU
    )


def test_best_format_respects_candidate_restriction():
    best = hf_check_best_packing_format(
        4, 32, False, True, device=DEVICE.CPU, formats=[FORMAT.GPTQ_P]
    )
    assert best == FORMAT.GPTQ_P


def test_best_format_for_awq_returns_gemm():
    best = hf_check_best_packing_format(
        4, 32, False, False, quant_method=METHOD.AWQ, device=DEVICE.CPU
    )
    assert best == FORMAT.GEMM


def test_best_format_raises_when_nothing_is_feasible():
    # No kernel supports 1-bit packing.
    with pytest.raises(ValueError):
        hf_check_best_packing_format(1, 32, False, True, device=DEVICE.CPU)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_hf_pack_layer_matches_pack_original(bits):
    linear, scales, zeros, g_idx = _make_inputs(bits)

    expected = _make_gptq_module(bits=bits)
    expected.pack_original(linear, scales, zeros, g_idx)

    actual = _make_gptq_module(bits=bits)
    # The v2 flavor keeps the raw packer's words; the default gptq flavor
    # additionally converts to the v1 (stored zero point minus one) layout.
    returned = hf_pack_layer(
        actual, linear, scales, zeros, g_idx, checkpoint_format=FORMAT.GPTQ_V2
    )

    assert returned is actual
    _assert_packed_equal(expected, actual)


def test_hf_pack_layer_synthesizes_symmetric_zeros():
    linear, scales, zeros, g_idx = _make_inputs(4)

    explicit = _make_gptq_module(sym=True)
    explicit.pack_original(linear, scales, torch.full_like(zeros, 1 << 3), g_idx)

    module = _make_gptq_module(sym=True)
    hf_pack_layer(
        module, linear, scales, None, g_idx, checkpoint_format=FORMAT.GPTQ_V2
    )

    _assert_packed_equal(explicit, module)


def test_hf_pack_layer_requires_zeros_for_asymmetric():
    linear, scales, _, g_idx = _make_inputs(4)
    module = _make_gptq_module(sym=False)

    with pytest.raises(ValueError):
        hf_pack_layer(module, linear, scales, None, g_idx)


def test_hf_pack_layer_rejects_non_quant_linear():
    linear, scales, zeros, g_idx = _make_inputs(4)

    with pytest.raises(TypeError):
        hf_pack_layer(linear, linear, scales, zeros, g_idx)


def test_hf_pack_layer_block_impl_matches_original():
    linear, scales, zeros, g_idx = _make_inputs(4)

    original = _make_gptq_module()
    hf_pack_layer(original, linear, scales, zeros, g_idx, pack_impl="original")

    block = _make_gptq_module()
    hf_pack_layer(block, linear, scales, zeros, g_idx, pack_impl="block")

    _assert_packed_equal(original, block)


def test_hf_pack_layer_gpu_impl_falls_back_on_cpu():
    if torch.cuda.is_available():
        pytest.skip("CPU fallback path is only exercised without CUDA")

    linear, scales, zeros, g_idx = _make_inputs(4)

    original = _make_gptq_module()
    hf_pack_layer(original, linear, scales, zeros, g_idx)

    fallback = _make_gptq_module()
    hf_pack_layer(fallback, linear, scales, zeros, g_idx, pack_impl="gpu")

    _assert_packed_equal(original, fallback)


def test_hf_pack_layer_runs_post_init_when_requested(monkeypatch):
    linear, scales, zeros, g_idx = _make_inputs(4)
    module = _make_gptq_module()

    calls = []
    monkeypatch.setattr(TorchLinear, "post_init", lambda self: calls.append(self))

    hf_pack_layer(module, linear, scales, zeros, g_idx, post_init=True)

    assert calls == [module]


def test_hf_pack_layer_dispatches_awq_kernels():
    linear, scales, zeros, g_idx = _make_inputs(4)

    expected = _make_awq_module()
    expected.pack(linear, scales, zeros, g_idx)

    actual = _make_awq_module()
    hf_pack_layer(actual, linear, scales, zeros, g_idx)

    _assert_packed_equal(expected, actual)


def test_hf_pack_layer_awq_synthesizes_symmetric_zeros():
    linear, scales, zeros, g_idx = _make_inputs(4)

    explicit = _make_awq_module(sym=True)
    explicit.pack(linear, scales, torch.full_like(zeros, 1 << 3), g_idx)

    module = _make_awq_module(sym=True)
    hf_pack_layer(module, linear, scales, None, g_idx)

    _assert_packed_equal(explicit, module)


def test_hf_pack_method_matches_module_level_api():
    linear, scales, zeros, g_idx = _make_inputs(4)

    method_module = _make_gptq_module()
    returned = method_module.hf_pack(linear, scales, zeros, g_idx)

    function_module = _make_gptq_module()
    hf_pack_layer(function_module, linear, scales, zeros, g_idx)

    assert returned is method_module
    _assert_packed_equal(method_module, function_module)


def test_hf_pack_layer_dispatches_allspark_awq():
    """A declared AWQ kernel must not be rejected for lacking `pack_original`.

    AllSpark labels its backend `QUANT_TYPE="allspark"` while declaring
    `METHOD.AWQ`; the common helper must route it to its AWQ `pack()`.
    """
    from unittest.mock import patch

    allspark = pytest.importorskip("gptqmodel.nn_modules.qlinear.allspark_awq")
    AllSparkAwqLinear = allspark.AllSparkAwqLinear

    def _make_allspark():
        with patch.object(AllSparkAwqLinear, "cached_validate_once", return_value=(True, None)):
            return AllSparkAwqLinear(
                bits=8,
                group_size=-1,
                desc_act=False,
                sym=False,
                in_features=128,
                out_features=128,
                bias=False,
                register_buffers=True,
            )

    linear = nn.Linear(128, 128, bias=False)
    with torch.no_grad():
        linear.weight.zero_()
    scales = torch.ones(128, 1)
    zeros = torch.full((128, 1), 128, dtype=torch.int32)

    module = _make_allspark()
    hf_pack_layer(module, linear, scales, zeros, post_init=False)

    reference = _make_allspark()
    reference.pack(linear, scales, zeros)

    _assert_packed_equal(module, reference)


def test_hf_post_init_initializes_single_layer(monkeypatch):
    module = _make_gptq_module()
    calls = []
    monkeypatch.setattr(TorchLinear, "post_init", lambda self: calls.append(self))

    assert hf_post_init(module) is module
    assert calls == [module]


def test_hf_post_init_initializes_container_children(monkeypatch):
    container = nn.Module()
    container.first = _make_gptq_module()
    container.second = _make_gptq_module()
    calls = []
    monkeypatch.setattr(TorchLinear, "post_init", lambda self: calls.append(self))

    assert hf_post_init(container) is container
    assert calls == [container.first, container.second]


def test_hf_post_init_rejects_non_module():
    with pytest.raises(TypeError):
        hf_post_init("not-a-module")


def test_hf_repack_layer_same_backend_is_noop():
    linear, scales, zeros, g_idx = _make_inputs(4)
    module = _make_gptq_module()
    hf_pack_layer(module, linear, scales, zeros, g_idx)

    assert hf_repack_layer(module, BACKEND.GPTQ_TORCH) is module


def test_hf_repack_layer_between_compatible_kernels():
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    linear, scales, zeros, g_idx = _make_inputs(4)
    source = _make_gptq_module()
    hf_pack_layer(source, linear, scales, zeros, g_idx, checkpoint_format=FORMAT.GPTQ_V2)
    # Model packing commonly exports a v1 GPTQ checkpoint after packing.
    convert_gptq_v2_to_v1_format_module(source)

    target = hf_repack_layer(source, BACKEND.GPTQ_TORCH_ATEN)

    assert isinstance(target, TorchAtenLinear)
    for key in ("qweight", "scales", "g_idx"):
        assert torch.equal(getattr(source, key), getattr(target, key))
    assert target.qzero_format() == 2

    # Compare inference with an independently packed v2 reference, rather
    # than with the v1 checkpoint source itself.
    reference = _make_gptq_module()
    hf_pack_layer(
        reference,
        linear,
        scales,
        zeros,
        g_idx,
        checkpoint_format=FORMAT.GPTQ_V2,
        post_init=True,
    )

    x = torch.randn(3, 128)
    with torch.no_grad():
        torch.testing.assert_close(target(x), reference(x))


def test_hf_repack_layer_preserves_gptq_v1_zero_points():
    """Issue #4095: repacking a GPTQ v1 layer must not shift zero points by one.

    `_copy_packed_state` copies raw named buffers and propagates
    `_checkpoint_format_on_disk` so in-memory zero points and serialized
    `state_dict()` remain consistent without off-by-one shifts.
    """
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    linear, scales, zeros, g_idx = _make_inputs(4)
    source = _make_gptq_module()
    hf_pack_layer(source, linear, scales, zeros, g_idx, checkpoint_format=FORMAT.GPTQ, post_init=True)

    target = hf_repack_layer(source, BACKEND.GPTQ_TORCH_ATEN)

    from gptqmodel.utils.model_dequant import unpack_cols

    source_logical = unpack_cols(source.qzeros, 4)
    target_logical = unpack_cols(target.qzeros, 4)
    assert torch.equal(source_logical, target_logical)
    assert getattr(target, "_checkpoint_format_on_disk", None) == FORMAT.GPTQ

    source_sd = unpack_cols(source.state_dict()["qzeros"], 4)
    target_sd = unpack_cols(target.state_dict()["qzeros"], 4)
    assert torch.equal(source_sd, target_sd)


def test_hf_repack_layer_preserves_awq_bfloat16_checkpoint_buffers():
    """`dtype` selects the activation dtype, not checkpoint storage width.

    A finite BF16 bias outside the FP16 range must survive the repack; copying
    it into an FP16 allocation turns it into infinity.
    """
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    linear = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.fill_(65536.0)

    source = AwqTorchLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=64,
        bias=True,
        backend=BACKEND.AWQ_TORCH,
        register_buffers=True,
    )
    hf_pack_layer(
        source,
        linear,
        torch.ones(64, 4, dtype=torch.bfloat16),
        torch.full((64, 4), 8, dtype=torch.int32),
        post_init=True,
    )

    target = hf_repack_layer(
        source, BACKEND.AWQ_TORCH_ATEN, device="cpu", dtype=torch.bfloat16
    )

    assert target.bias.dtype == torch.bfloat16
    assert target.scales.dtype == torch.bfloat16
    assert torch.equal(target.bias, source.bias)
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        target_out = target(x)
        source_out = source(x)
    assert torch.isfinite(target_out).all()
    # Zero weights, so the projection returns the bias exactly.
    assert torch.equal(target_out, torch.full_like(target_out, 65536.0))
    assert torch.equal(target_out, source_out)


def test_hf_repack_layer_preserves_awq_fp32_checkpoint_scales():
    """A tiny FP32 scale must not be narrowed to zero during a repack."""
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    torch.manual_seed(0)
    linear = nn.Linear(128, 64, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.1)

    scales = torch.full((64, 4), 2.0 ** -30, dtype=torch.float32)
    zeros = torch.full((64, 4), 8, dtype=torch.int32)
    source = AwqTorchLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=64,
        bias=False,
        backend=BACKEND.AWQ_TORCH,
        register_buffers=True,
    )
    hf_pack_layer(source, linear, scales, zeros, post_init=True)
    assert source.scales.dtype == torch.float32

    target = hf_repack_layer(source, BACKEND.AWQ_TORCH_ATEN, device="cpu")
    assert target.scales.dtype == torch.float32
    assert torch.equal(target.scales, source.scales)
    # FP16 cannot represent 2 ** -30; the copy must not underflow it to zero.
    assert source.scales.abs().max() < torch.finfo(torch.float16).tiny
    assert (target.scales != 0).all()

    x = torch.randn(2, 128)
    with torch.no_grad():
        target_out = target(x)
    assert (target_out != 0).any()


def test_hf_repack_layer_rejects_unsupported_target():
    linear, scales, zeros, g_idx = _make_inputs(4)
    module = _make_gptq_module()
    hf_pack_layer(module, linear, scales, zeros, g_idx)

    # Marlin requires CUDA, so the CPU-only target must be rejected.
    with pytest.raises(ValueError):
        hf_repack_layer(module, BACKEND.MARLIN, device=DEVICE.CPU)


def test_hf_repack_layer_rejects_non_quant_linear():
    linear, _, _, _ = _make_inputs(4)

    with pytest.raises(TypeError):
        hf_repack_layer(linear, BACKEND.GPTQ_TORCH)


def test_hf_repack_layer_moves_target_to_requested_device():
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    linear, scales, zeros, g_idx = _make_inputs(4)
    source = _make_gptq_module()
    hf_pack_layer(source, linear, scales, zeros, g_idx)

    target = hf_repack_layer(source, BACKEND.GPTQ_TORCH_ATEN, device="cpu")

    assert target.qweight.device.type == "cpu"


def test_hf_repack_layer_requires_packed_source():
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    unpacked = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=128,
        out_features=64,
        pack_dtype=torch.int32,
        backend=BACKEND.GPTQ_TORCH,
        bias=False,
        register_buffers=False,
    )

    with pytest.raises(ValueError):
        hf_repack_layer(unpacked, BACKEND.GPTQ_TORCH_ATEN)


def test_hf_repack_layer_rejects_abi_transforming_source(monkeypatch):
    linear, scales, zeros, g_idx = _make_inputs(4)
    source = _make_gptq_module()
    hf_pack_layer(source, linear, scales, zeros, g_idx)

    # Marlin-style kernels repack their buffers into a private runtime ABI in
    # post_init(); copying those buffers out would be silently wrong.
    monkeypatch.setattr(TorchLinear, "QUANT_TYPE", "marlin")

    with pytest.raises(NotImplementedError):
        hf_repack_layer(source, BACKEND.GPTQ_TORCH_ATEN)


def test_hf_repack_layer_aligns_v1_v2_qzero_flavor(monkeypatch):
    if not _torch_aten_available():
        pytest.skip("torch aten int4 CPU ops are unavailable in this build")

    linear, scales, zeros, g_idx = _make_inputs(4)
    source = _make_gptq_module()
    hf_pack_layer(source, linear, scales, zeros, g_idx)
    convert_gptq_v1_to_v2_format_module(source)

    # Simulate a v1-native target (like Marlin): the copied v2 qzeros must be
    # converted back to the checkpoint v1 domain.
    monkeypatch.setattr(TorchAtenLinear, "TRAITS", TorchAtenLinear.TRAITS - {KERNEL_TRAIT.REQUIRES_FORMAT_V2})
    target = hf_repack_layer(source, BACKEND.GPTQ_TORCH_ATEN)

    from gptqmodel.utils.model_dequant import pack_cols, unpack_cols

    v1_fields = (unpack_cols(source.qzeros, 4) - 1) & 15
    expected = pack_cols(v1_fields, 4, pack_dtype=torch.int32)
    assert torch.equal(target.qzeros, expected)
    assert target.qzero_format() == 1


def test_hf_pack_layer_honors_checkpoint_format():
    linear, scales, zeros, g_idx = _make_inputs(4)
    module = _make_gptq_module()

    hf_pack_layer(
        module,
        linear,
        scales,
        zeros,
        g_idx,
        checkpoint_format=FORMAT.GPTQ_V2,
    )

    assert module.qzero_format() == 2


def test_hf_pack_layer_resets_qzero_format_when_reusing_module():
    linear, scales, zeros, g_idx = _make_inputs(4)

    reused = _make_gptq_module()
    hf_pack_layer(reused, linear, scales, zeros, g_idx, checkpoint_format=FORMAT.GPTQ_V2)
    assert reused.qzero_format() == 2

    # Simulate a module previously converted to the v1 (stored zero point minus
    # one) layout. A second raw pack writes fresh v2-layout words and must not
    # inherit the stale metadata, or the words would decode one high.
    convert_gptq_v2_to_v1_format_module(reused)
    assert reused.qzero_format() == 1

    hf_pack_layer(reused, linear, scales, zeros, g_idx, checkpoint_format=FORMAT.GPTQ)

    shifts = torch.arange(8, dtype=torch.int64).mul(4).view(1, 1, 8)
    v1_fields = (zeros.to(torch.int64) - 1) & 15
    expected_qzeros = (
        v1_fields.T.contiguous().view(v1_fields.shape[1], v1_fields.shape[0] // 8, 8)
        << shifts
    ).sum(dim=-1).to(torch.int32)
    # The fresh words are converted to the v1 layout (zp-1 per field) because
    # the module requires the v2 runtime layout; a stale format=1 mark would
    # have skipped this conversion and left v2 words labeled v1.
    assert reused.qzero_format() == 1
    assert torch.equal(reused.qzeros, expected_qzeros)


def test_hf_pack_layer_post_init_restores_v2_runtime_layout():
    """A `gptq` request leaves zp-1 words for export, but `post_init=True`
    means the caller wants a usable module: flag-blind torch decoding must see
    the restored v2 layout, or every weight decodes one scale too high."""
    module = _make_gptq_module(bits=4, sym=True)
    linear = nn.Linear(128, 64, bias=False)
    with torch.no_grad():
        linear.weight.zero_()

    g_idx = torch.arange(128, dtype=torch.int32) // 32
    scales = torch.ones(64, 4, dtype=torch.float32)
    zeros = torch.full((64, 4), 8, dtype=torch.int32)

    hf_pack_layer(module, linear, scales, zeros, g_idx, post_init=True)
    assert module.qzero_format() == 2

    x = torch.randn(2, 128)
    # Zero weights: codes equal the zero point, so output must be exactly 0;
    # decoding zp-1 words raw would return +scale instead.
    assert torch.equal(module(x), torch.zeros(2, 64))

    from gptqmodel.utils.model_dequant import unpack_cols

    assert getattr(module, "_checkpoint_format_on_disk", None) == FORMAT.GPTQ
    # state_dict() emits checkpoint layout (v1: zero point - 1 = 7)
    assert unpack_cols(module.state_dict()["qzeros"], 4)[0, 0].item() == 7


@pytest.mark.parametrize("container", [False, True])
def test_hf_post_init_restores_gptq_v2_runtime_layout(container):
    """The split pack/initialize lifecycle must match `post_init=True`.

    `hf_pack_layer(..., post_init=False)` leaves the v1 export layout.  The
    standalone `hf_post_init` helper must restore the v2 runtime zero points
    before calling `post_init()`, otherwise every weight decodes one scale high.
    """
    module = _make_gptq_module(bits=4, sym=True)
    linear = nn.Linear(128, 64, bias=False)
    with torch.no_grad():
        linear.weight.zero_()

    g_idx = torch.arange(128, dtype=torch.int32) // 32
    scales = torch.ones(64, 4, dtype=torch.float32)
    zeros = torch.full((64, 4), 8, dtype=torch.int32)

    hf_pack_layer(
        module,
        linear,
        scales,
        zeros,
        g_idx,
        checkpoint_format=FORMAT.GPTQ,
        post_init=False,
    )
    assert module.qzero_format() == 1

    hf_post_init(nn.Sequential(module) if container else module)
    assert module.qzero_format() == 2

    x = torch.randn(2, 128)
    assert torch.equal(module(x), torch.zeros(2, 64))

    from gptqmodel.utils.model_dequant import unpack_cols

    assert getattr(module, "_checkpoint_format_on_disk", None) == FORMAT.GPTQ
    assert unpack_cols(module.state_dict()["qzeros"], 4)[0, 0].item() == 7


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_gptq_format_module_conversion_shifts_fields_without_borrow(bits):
    """v1 stores (zero point - 1) per packed field: a packed-word `-= 1`
    borrows into the next field when a zero point is 0, and `+= 1` carries
    when a stored field is maxed."""
    from gptqmodel.utils.model_dequant import pack_cols, unpack_cols

    pack_factor = 32 // bits
    # A 0 field next to nonzero neighbors: the case that borrows/carries.
    fields = torch.full((1, pack_factor), 1 << (bits - 1), dtype=torch.int32)
    fields[0, 0] = 0

    module = _make_gptq_module(bits=bits)
    module.qzeros.data = pack_cols(fields, bits, pack_dtype=torch.int32).clone()
    module.qzero_format(format=2)

    convert_gptq_v2_to_v1_format_module(module)
    assert module.qzero_format() == 1
    expected_v1 = (fields - 1) & ((1 << bits) - 1)
    assert torch.equal(unpack_cols(module.qzeros, bits), expected_v1)

    convert_gptq_v1_to_v2_format_module(module)
    assert module.qzero_format() == 2
    assert torch.equal(unpack_cols(module.qzeros, bits), fields)


def test_hf_pack_layer_reports_missing_scales():
    module = _make_gptq_module(sym=True)
    with pytest.raises(ValueError, match="scales.*required"):
        hf_pack_layer(module, nn.Linear(128, 64, bias=False), None, None, None)


# ---------------------------------------------------------------------------
# CUDA coverage
# ---------------------------------------------------------------------------


def _cuda_device(index: int = 0) -> str:
    return f"cuda:{index}"


@pytest.mark.cuda
def test_gpu_feasibility_and_best_format():
    if not requires_nvidia_cuda():
        pytest.skip("an NVIDIA CUDA device is required for GPU feasibility checks")

    device = _cuda_device()
    # Marlin has no raw-weight packer; it is a repack target that consumes
    # GPTQ-packed tensors.
    assert not hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.MARLIN, device=device
    )
    assert hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.MARLIN, device=device, repack=True
    )
    # Asymmetric GPTQ checkpoints are repack targets too: #5924 added the
    # uint4/uint8 native zero-point kernels, so a symmetric-only expectation
    # is stale. Activation order (desc_act) still has no asymmetric image, so
    # a validated layer geometry must reject that combination.
    assert hf_check_packing_feasibility(
        4, 32, False, False, backend=BACKEND.MARLIN, device=device, repack=True
    )
    assert not hf_check_packing_feasibility(
        4,
        32,
        True,
        False,
        backend=BACKEND.MARLIN,
        device=device,
        repack=True,
        in_features=128,
        out_features=64,
    )

    best = hf_check_best_packing_format(4, 32, False, True, device=device)
    assert hf_check_packing_feasibility(
        4, 32, False, True, format=best, device=device
    )


@pytest.mark.cuda
def test_hf_pack_layer_gpu_impl_matches_original():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for GPU packing")

    linear, scales, zeros, g_idx = _make_inputs(4)

    original = _make_gptq_module()
    hf_pack_layer(original, linear, scales, zeros, g_idx, pack_impl="original")

    gpu = _make_gptq_module()
    hf_pack_layer(gpu, linear, scales, zeros, g_idx, pack_impl="gpu", device=_cuda_device())

    # GPU packing is a compute accelerator only: like the CPU packers, the
    # packed buffers are registered on CPU for later device placement.
    assert gpu.qweight.device.type == "cpu"
    _assert_packed_equal(original, gpu)


@pytest.mark.cuda
def test_hf_repack_layer_to_marlin_matches_source():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Marlin repack target")

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils.marlin import marlin_runtime_available, marlin_runtime_error

    if not marlin_runtime_available(torch.float16):
        pytest.skip(f"Marlin runtime unavailable: {marlin_runtime_error(torch.float16)}")

    device = _cuda_device()
    linear, scales, _, g_idx = _make_inputs(4, group_size=128)

    # Marlin supports symmetric 4-bit weights only.
    source = _make_gptq_module(group_size=128, sym=True)
    # Torch forward consumes logical (v2) zeros, while the repack API aligns
    # the copied buffers to Marlin's convention itself.
    hf_pack_layer(source, linear, scales, None, g_idx, checkpoint_format=FORMAT.GPTQ_V2)
    source.to(device)

    target = hf_repack_layer(source, BACKEND.MARLIN, device=device)

    assert isinstance(target, MarlinLinear)
    assert target.qweight.device.type == "cuda"

    x = torch.randn(4, 128, dtype=torch.float16, device=device)
    with torch.no_grad():
        torch.testing.assert_close(target(x), source(x), atol=2e-3, rtol=2e-3)


@pytest.mark.cuda
def test_hf_repack_layer_to_exllama_v2_with_scratch_space():
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required for the non-zero ordinal check")

    from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
    from gptqmodel.utils.exllamav2 import (
        ScratchSpace,
        exllamav2_gptq_runtime_available,
        exllamav2_gptq_runtime_error,
    )

    if not exllamav2_gptq_runtime_available():
        pytest.skip(f"ExllamaV2 runtime unavailable: {exllamav2_gptq_runtime_error()}")

    device = _cuda_device(1)
    linear, scales, zeros, g_idx = _make_inputs(4, group_size=32)

    source = _make_gptq_module(group_size=32)
    hf_pack_layer(
        source,
        linear,
        scales,
        zeros,
        g_idx,
        checkpoint_format=FORMAT.GPTQ_V2,
    )
    convert_gptq_v2_to_v1_format_module(source)
    source.to(device)

    # ExllamaV2 needs a scratch space sized from the target module, so the
    # caller builds it and post-inits through the stable API.
    target = hf_repack_layer(
        source, BACKEND.GPTQ_EXLLAMA_V2, device=device, post_init=False
    )
    assert isinstance(target, ExllamaV2Linear)
    assert target.qweight.device.type == "cuda"

    hf_post_init(
        target,
        scratch_space=ScratchSpace(scratch_bytes=target.temp_dq_size(), dev=device),
    )

    reference = _make_gptq_module(group_size=32)
    hf_pack_layer(
        reference,
        linear,
        scales,
        zeros,
        g_idx,
        checkpoint_format=FORMAT.GPTQ_V2,
    )
    reference.to(device)

    x = torch.randn(4, 128, dtype=torch.float16, device=device)
    with torch.no_grad():
        torch.testing.assert_close(target(x), reference(x), atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
def test_hf_packing_api_accepts_device_enum_and_ordinal():
    if torch.cuda.device_count() < 3:
        pytest.skip("Three CUDA devices are required for the ordinal check")

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils.marlin import marlin_runtime_available, marlin_runtime_error

    if not marlin_runtime_available(torch.float16):
        pytest.skip(f"Marlin runtime unavailable: {marlin_runtime_error(torch.float16)}")

    # DEVICE.CUDA covers every visible ordinal.
    assert hf_check_packing_feasibility(
        4, 32, False, True, backend=BACKEND.MARLIN, device=DEVICE.CUDA, repack=True
    )

    linear, scales, _, g_idx = _make_inputs(4, group_size=32)
    source = _make_gptq_module(group_size=32, sym=True)
    hf_pack_layer(source, linear, scales, None, g_idx)

    # Public integer device values are accelerator ordinals.
    target = hf_repack_layer(source, BACKEND.MARLIN, device=2)

    assert isinstance(target, MarlinLinear)
    assert target.qweight.device == torch.device("cuda:2")


def test_transformers_awq_replacement_calls_inbound_selector():
    from transformers import AwqConfig
    from transformers.integrations.awq import replace_with_awq_linear

    model = nn.Sequential(nn.Linear(128, 64, bias=False))
    config = AwqConfig(bits=4, group_size=32, backend="torch_awq", format="gemm")
    replace_with_awq_linear(model, quantization_config=config, device_map={"": "cpu"})
    assert isinstance(model[0], AwqTorchLinear)
    assert (model[0].in_features, model[0].out_features) == (128, 64)


def test_peft_distinguishes_awq_and_gptq_layers():
    other = pytest.importorskip("peft.utils.other")
    if not hasattr(other, "is_gptqmodel_awq_layer"):
        pytest.skip("PEFT version predates GPT-QModel AWQ dispatch")
    gptq = _make_gptq_module()
    awq = _make_awq_module()
    assert other.is_gptqmodel_quant_linear(gptq)
    assert not other.is_gptqmodel_awq_layer(gptq)
    assert other.is_gptqmodel_awq_layer(awq)
