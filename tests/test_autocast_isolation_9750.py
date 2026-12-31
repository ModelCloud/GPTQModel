# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Conformance tests for autocast isolation across calibration and solvers (#9750)."""

from __future__ import annotations

import contextlib
import threading

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization import foem as foem_mod
from gptqmodel.quantization import gptaq as gptaq_mod
from gptqmodel.quantization import gptq as gptq_mod
from gptqmodel.quantization import gsq_qqq as gsq_qqq_mod
from gptqmodel.quantization.config import (
    FITQConfig,
    FOEMConfig,
    GPTAQConfig,
    GPTQConfig,
    GSQConfig,
    JointQConfig,
    QQQConfig,
    QuantizeConfig,
)
from gptqmodel.quantization.fitq import FITQ
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.quantization.gptq import GPTQ, native_correction_precision
from gptqmodel.quantization.gsq_qqq import qqq_calibration_moments, refine_qqq_codes
from gptqmodel.quantization.gsq_scalar import refine_affine_scalar
from gptqmodel.quantization.jointq import JointQ
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.quantization.qqq_activation import qqq_activation_quantize


ALLOC_FAILURE = (
    "hipsolver error: HIPSOLVER_STATUS_ALLOC_FAILED, "
    "when calling `hipsolverDnSpotrf(...)`"
)
_SUPPORTED_DEVICES = ["cpu", "cuda"]


def _skip_if_unsupported_cuda(device: str) -> None:
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA with BF16 autocast support")


def _wrap(layer: nn.Module, native_inps=None) -> NamedModule:
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    if native_inps is not None:
        named.state[NATIVE_INPUTS_STATE_KEY] = native_inps
    return named


def _make_problem(device: str, *, out_features: int = 16, in_features: int = 32, seed: int = 9750):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x1 = (torch.randn(16, in_features, generator=generator, dtype=torch.float32) * 0.37 + 1.0625).to(device)
    x2 = (torch.randn(12, in_features, generator=generator, dtype=torch.float32) * 0.29 - 0.53125).to(device)
    n1 = (x1 + 0.4 * torch.randn(16, in_features, generator=generator, dtype=torch.float32).to(device))
    n2 = (x2 - 0.4 * torch.randn(12, in_features, generator=generator, dtype=torch.float32).to(device))
    weight = (torch.randn(out_features, in_features, generator=generator, dtype=torch.float32) * 0.25 + 0.03125).to(device)
    return weight, x1, x2, n1, n2


def _make_layer(weight: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device=weight.device)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


def _rel_error(actual: torch.Tensor, expected_fp64: torch.Tensor) -> float:
    actual_fp64 = actual.detach().cpu().double()
    expected = expected_fp64.detach().cpu().double()
    return float((actual_fp64 - expected).norm() / expected.norm())


def _assert_bit_equal(actual, expected, *, label: str) -> None:
    if isinstance(actual, tuple) and isinstance(expected, tuple):
        assert len(actual) == len(expected), f"{label}: tuple length mismatch"
        for idx, (item_a, item_b) in enumerate(zip(actual, expected)):
            _assert_bit_equal(item_a, item_b, label=f"{label}[{idx}]")
        return
    if isinstance(actual, list) and isinstance(expected, list):
        assert len(actual) == len(expected), f"{label}: list length mismatch"
        for idx, (item_a, item_b) in enumerate(zip(actual, expected)):
            _assert_bit_equal(item_a, item_b, label=f"{label}[{idx}]")
        return
    if actual is None or expected is None:
        assert actual is expected, f"{label}: {actual!r} != {expected!r}"
        return
    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"{label} drifted")
        return
    assert actual == expected, f"{label}: {actual!r} != {expected!r}"


def _build_gptaq(weight, n1, n2, *, alpha: float = 1.0):
    qcfg = QuantizeConfig(
        bits=4,
        group_size=8,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        offload=OffloadConfig(enabled=False),
        gptaq=GPTAQConfig(alpha=alpha),
    )
    task = GPTAQ(_wrap(_make_layer(weight), [n1.clone(), n2.clone()]), qcfg)
    task.quantizer.configure(perchannel=True)
    return task


def _build_foem(weight, n1, n2, *, alpha: float = 1.0, beta: float = 0.2):
    qcfg = QuantizeConfig(
        bits=4,
        group_size=8,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        offload=OffloadConfig(enabled=False),
        foem=FOEMConfig(alpha=alpha, beta=beta),
    )
    task = FOEM(_wrap(_make_layer(weight), [n1.clone(), n2.clone()]), qcfg)
    task.quantizer.configure(perchannel=True)
    return task


def _build_gptq(weight, **extra):
    qcfg = GPTQConfig(
        bits=4,
        group_size=8,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        offload=OffloadConfig(enabled=False),
        **extra,
    )
    task = GPTQ(_wrap(_make_layer(weight)), qcfg)
    task.quantizer.configure(perchannel=True)
    return task


def _build_qqq(weight, *, gsq: GSQConfig | None = None):
    qcfg = QQQConfig(
        bits=4,
        group_size=8,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        gsq=gsq,
    )
    task = QQQ(_wrap(_make_layer(weight)), qcfg)
    task.quantizer.configure(bits=4, perchannel=True, sym=True, groupsize=8)
    return task


def _build_fitq(weight):
    qcfg = FITQConfig(bits=3, keep=16)
    return FITQ(_wrap(_make_layer(weight)), qcfg, bits=3)


def _build_jointq(weight, *, device: str = "auto"):
    qcfg = GPTQConfig(
        bits=4,
        group_size=8,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        offload=OffloadConfig(enabled=False),
        jointq=JointQConfig(
            device=device,
            dtype="float32",
            regularization=0.0,
            retry_ratio=0.001,
            retry_regularization=0.125,
        ),
    )
    task = JointQ(_wrap(_make_layer(weight)), qcfg)
    task.quantizer.configure(perchannel=True)
    return task


def _fail_first_cuda_cholesky(monkeypatch) -> dict:
    real_dispatch = gptq_mod.linalg_dispatch
    state = {"failed": False, "devices": []}

    def flaky(name, *args, **kwargs):
        if name == "cholesky_ex":
            tensor = args[0]
            state["devices"].append(tensor.device.type)
            if tensor.device.type == "cuda" and not state["failed"]:
                state["failed"] = True
                raise RuntimeError(ALLOC_FAILURE)
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(gptq_mod, "linalg_dispatch", flaky)
    return state


def test_raw_cpu_bf16_probe_shows_narrowed_product_drift():
    x = torch.tensor([[1.0], [1.0625]], dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rounded = (x.T @ x).float()
        wide = torch.empty(1, 1, dtype=torch.float32)
        torch.mm(x.T, x, out=wide)
    assert rounded.item() != wide.item()


@pytest.mark.parametrize("raise_exc", [False, True])
def test_native_correction_precision_restores_cpu_state(raise_exc):
    assert not torch.is_autocast_enabled("cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.autocast("cpu", dtype=torch.float16):
            outer_dtype = torch.get_autocast_dtype("cpu")
            assert torch.is_autocast_enabled("cpu")
            assert outer_dtype is torch.float16

            def enter_guard():
                with native_correction_precision(None, "meta", torch.device("meta")):
                    assert not torch.is_autocast_enabled("cpu")
                    if raise_exc:
                        raise RuntimeError("injected failure")

            if raise_exc:
                with pytest.raises(RuntimeError, match="injected failure"):
                    enter_guard()
            else:
                enter_guard()

            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") is outer_dtype
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") is torch.bfloat16
    assert not torch.is_autocast_enabled("cpu")


@pytest.mark.parametrize("raise_exc", [False, True])
def test_native_correction_precision_normalizes_devices_and_include_cpu(raise_exc):
    _skip_if_unsupported_cuda("cuda")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with native_correction_precision("cuda:0", torch.device("cuda:0"), include_cpu=False):
                assert not torch.is_autocast_enabled("cuda")
                assert torch.is_autocast_enabled("cpu")
                assert torch.get_autocast_dtype("cpu") is torch.bfloat16
            assert torch.is_autocast_enabled("cuda")
            assert torch.is_autocast_enabled("cpu")

            def enter_both():
                with native_correction_precision("cuda:0", torch.device("cuda:0"), None):
                    assert not torch.is_autocast_enabled("cuda")
                    assert not torch.is_autocast_enabled("cpu")
                    if raise_exc:
                        raise ValueError("injected cuda failure")

            if raise_exc:
                with pytest.raises(ValueError, match="injected cuda failure"):
                    enter_both()
            else:
                enter_both()

            assert torch.is_autocast_enabled("cuda")
            assert torch.get_autocast_dtype("cuda") is torch.bfloat16
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") is torch.bfloat16


def test_native_correction_precision_is_thread_local():
    ready = threading.Barrier(2)
    release = threading.Event()
    observed = {}
    errors = []

    def worker_guarded():
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                with native_correction_precision("cpu"):
                    observed["guarded_inside"] = torch.is_autocast_enabled("cpu")
                    ready.wait(timeout=5)
                    assert release.wait(timeout=5)
                observed["guarded_after"] = torch.is_autocast_enabled("cpu")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def worker_caller():
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                ready.wait(timeout=5)
                observed["other_thread_enabled"] = torch.is_autocast_enabled("cpu")
                observed["other_thread_dtype"] = torch.get_autocast_dtype("cpu")
                release.set()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    t1 = threading.Thread(target=worker_guarded)
    t2 = threading.Thread(target=worker_caller)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not errors
    assert observed == {
        "guarded_inside": False,
        "guarded_after": True,
        "other_thread_enabled": True,
        "other_thread_dtype": torch.bfloat16,
    }


@pytest.mark.parametrize("device", _SUPPORTED_DEVICES)
@pytest.mark.parametrize("method", ["gptaq", "foem", "gptq", "qqq", "qqq_gsq", "fitq", "jointq"])
def test_capture_conformance_matches_baseline_and_fp64_oracle(device, method):
    _skip_if_unsupported_cuda(device)
    weight, x1, x2, n1, n2 = _make_problem(device)
    gsq_cfg = GSQConfig(enabled=True, steps=3, candidates=5)

    def capture(first_ac: bool, later_ac: bool):
        if method == "gptaq":
            task = _build_gptaq(weight, n1, n2)
        elif method == "foem":
            task = _build_foem(weight, n1, n2)
        elif method == "gptq":
            task = _build_gptq(weight)
        elif method == "qqq":
            task = _build_qqq(weight)
        elif method == "qqq_gsq":
            task = _build_qqq(weight, gsq=gsq_cfg)
        elif method == "fitq":
            task = _build_fitq(weight)
        else:
            task = _build_jointq(weight)

        with torch.autocast(device, dtype=torch.bfloat16, enabled=first_ac):
            if method in ("gptaq", "foem"):
                task.add_batch(x1, None, batch_index=0)
            else:
                task.add_batch(x1, None)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=later_ac):
            if method in ("gptaq", "foem"):
                task.add_batch(x2, None, batch_index=1)
            else:
                task.add_batch(x2, None)

        if method in ("gptaq", "foem"):
            return task.nsamples, task.H.clone(), task.dXXT.clone()
        if method in ("gptq", "jointq"):
            return task.nsamples, task.finalize_hessian().clone(), None
        if method == "fitq":
            return task.nsamples, task.materialize_hessian().clone(), None
        h_mat = task.materialize_hessian().clone()
        if method == "qqq":
            return task.nsamples, h_mat, None
        hq, cross, count = task._gsq_moments[torch.device(device if device == "cpu" else "cuda:0")]
        return task.nsamples, h_mat, (hq.clone(), cross.clone(), count)

    base = capture(False, False)
    for label, flags in (("first_only", (True, False)), ("later_only", (False, True))):
        actual = capture(*flags)
        _assert_bit_equal(actual, base, label=f"{method}/{device}/{label}")

    x1_64, x2_64 = x1.cpu().double(), x2.cpu().double()
    n1_64, n2_64 = n1.cpu().double(), n2.cpu().double()
    total_tokens = x1.shape[0] + x2.shape[0]
    gram_sum = x1_64.T @ x1_64 + x2_64.T @ x2_64
    cross_sum = (n1_64 - x1_64).T @ x1_64 + (n2_64 - x2_64).T @ x2_64
    assert base[0] == total_tokens

    if method == "gptaq":
        # Two 2D batches count as two requests: factor = 2 / 2 = 1.0.
        assert _rel_error(base[1], gram_sum) <= 1e-6
        assert _rel_error(base[2], cross_sum) <= 1e-6
    elif method == "foem":
        factor = 2.0 / total_tokens
        assert _rel_error(base[1], factor * gram_sum) <= 1e-6
        assert _rel_error(base[2], factor * cross_sum) <= 1e-6
    elif method in ("gptq", "jointq", "qqq"):
        assert _rel_error(base[1], (2.0 / total_tokens) * gram_sum) <= 1e-6
    elif method == "fitq":
        assert _rel_error(base[1], gram_sum / total_tokens) <= 1e-6
    else:
        assert _rel_error(base[1], (2.0 / total_tokens) * gram_sum) <= 1e-6
        hq_ref = torch.zeros((weight.shape[1], weight.shape[1]), dtype=torch.float64)
        cr_ref = torch.zeros_like(hq_ref)
        for batch in (x1, x2):
            codes, scale = qqq_activation_quantize(batch)
            deployed = codes.cpu().double() * scale.cpu().double()
            hq_ref += deployed.T @ deployed
            cr_ref += (batch.cpu().double() - deployed).T @ deployed
        assert base[2][2] == total_tokens
        assert _rel_error(base[2][0], hq_ref) <= 1e-6
        assert (base[2][1].cpu().double() - cr_ref).abs().max() <= 1e-6 * max(1.0, cr_ref.abs().max())


@pytest.mark.parametrize("device", _SUPPORTED_DEVICES)
@pytest.mark.parametrize(
    "method",
    ["gptaq", "foem", "gptq", "gptq_mse", "gptq_gsq", "qqq", "qqq_gsq", "fitq", "jointq"],
)
def test_solve_conformance_matches_baseline_under_bf16_autocast(device, method):
    _skip_if_unsupported_cuda(device)
    weight, x1, x2, n1, n2 = _make_problem(device)
    gsq_cfg = GSQConfig(enabled=True, steps=3, candidates=5, learn_scales=True)
    qqq_gsq_cfg = GSQConfig(enabled=True, steps=3, candidates=5)

    def run(solve_ac: bool):
        if method == "gptaq":
            task = _build_gptaq(weight, n1, n2)
        elif method == "foem":
            task = _build_foem(weight, n1, n2)
        elif method == "gptq":
            task = _build_gptq(weight)
        elif method == "gptq_mse":
            task = _build_gptq(weight, mse=2.4)
        elif method == "gptq_gsq":
            task = _build_gptq(weight, gsq=gsq_cfg)
        elif method == "qqq":
            task = _build_qqq(weight)
        elif method == "qqq_gsq":
            task = _build_qqq(weight, gsq=qqq_gsq_cfg)
        elif method == "fitq":
            task = _build_fitq(weight)
        else:
            task = _build_jointq(weight)

        if method in ("gptaq", "foem"):
            task.add_batch(x1, None, batch_index=0)
            task.add_batch(x2, None, batch_index=1)
        else:
            task.add_batch(x1, None)
            task.add_batch(x2, None)

        with torch.autocast(device, dtype=torch.bfloat16, enabled=solve_ac):
            assert torch.is_autocast_enabled(device) is solve_ac
            if method == "fitq":
                res, _dur, loss = task.quantize()
                out = (
                    res.code,
                    res.unit,
                    res.streams,
                    res.s_row,
                    res.sign_in,
                    res.sign_out,
                    res.quantized_weight,
                    loss,
                )
            else:
                res = task.quantize(blocksize=8)
                if method.startswith("qqq"):
                    out = (res[0], res[1], res[2], res[3], res[5], res[6], res[7], res[8])
                else:
                    out = (res[0], res[1], res[2], res[3], res[5], res[6], res[7])
            assert torch.is_autocast_enabled(device) is solve_ac

        if method == "jointq":
            assert task.jointq_diagnostics.get("retried") is True
        if method == "gptq_gsq":
            assert task.gsq_diagnostics["objective"] == "calibration_hessian"
        return out

    baseline = run(False)
    actual = run(True)
    _assert_bit_equal(actual, baseline, label=f"solve/{method}/{device}")


@pytest.mark.parametrize("chunked", [False, True])
def test_gsq_helpers_match_baseline_under_cpu_bf16_autocast(chunked):
    rows, width = 5, 8
    generator = torch.Generator().manual_seed(9750)
    target = torch.randn(rows, width, generator=generator) * 0.35 + 0.125
    hessian = torch.randn(16, width, generator=generator) * 0.4 + 1.0625
    hessian = hessian.T @ hessian
    cross = torch.randn(width, width, generator=generator) * 0.08
    max_bytes = 2 * width * 4 * 4 if chunked else 64 * 1024**2
    config = GSQConfig(enabled=True, steps=4, candidates=4, max_candidate_bytes=max_bytes)

    affine_w = torch.zeros((rows, width))
    affine_s = torch.full((rows, 1), 0.25)
    affine_z = torch.full_like(affine_s, 8)
    g_idx = torch.zeros(width, dtype=torch.int32)

    def run_affine(enabled: bool):
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            res = refine_affine_scalar(
                affine_w,
                affine_s,
                affine_z,
                g_idx,
                target=target,
                bits=4,
                config=config,
                hessian=hessian,
                cross_moment=cross,
            )
        return (res.weight, res.scales, res.zeros, res.g_idx, res.before, res.after, res.history)

    _assert_bit_equal(run_affine(True), run_affine(False), label=f"refine_affine/chunked={chunked}")

    qqq_codes = torch.full((rows, width), 8, dtype=torch.int32)
    qqq_scales = torch.full((rows, 1), 0.25)

    def run_qqq(enabled: bool):
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            return refine_qqq_codes(
                qqq_codes,
                qqq_scales,
                target=target,
                group_size=-1,
                hessian=hessian,
                cross_moment=cross,
                config=config,
            )

    _assert_bit_equal(run_qqq(True), run_qqq(False), label=f"refine_qqq/chunked={chunked}")


def test_jointq_cross_device_retry_preserves_caller_autocast_and_outputs():
    _skip_if_unsupported_cuda("cuda")
    weight, x1, x2, _n1, _n2 = _make_problem("cuda")

    def run(enabled: bool):
        task = _build_jointq(weight, device="cpu")
        task.add_batch(x1, None)
        task.add_batch(x2, None)
        with (
            torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled),
        ):
            res = task.quantize(blocksize=8)
            assert torch.is_autocast_enabled("cpu") is enabled
            assert torch.is_autocast_enabled("cuda") is enabled
        assert task.jointq_diagnostics.get("retried") is True
        return (res[0], res[1], res[2], res[3], res[5], res[6], res[7])

    _assert_bit_equal(run(True), run(False), label="jointq/cross_device_retry")


@pytest.mark.parametrize("method", ["gptaq", "foem", "gptq", "qqq"])
def test_cuda_to_cpu_allocation_retry_under_bf16_autocast(monkeypatch, method):
    _skip_if_unsupported_cuda("cuda")
    weight, x1, x2, n1, n2 = _make_problem("cuda")

    def run(enabled: bool):
        state = _fail_first_cuda_cholesky(monkeypatch)
        if method == "gptaq":
            task = _build_gptaq(weight, n1, n2)
            task.add_batch(x1, None, batch_index=0)
            task.add_batch(x2, None, batch_index=1)
        elif method == "foem":
            task = _build_foem(weight, n1, n2)
            task.add_batch(x1, None, batch_index=0)
            task.add_batch(x2, None, batch_index=1)
        elif method == "gptq":
            task = _build_gptq(weight)
            task.add_batch(x1, None)
            task.add_batch(x2, None)
        else:
            task = _build_qqq(weight)
            task.add_batch(x1, None)
            task.add_batch(x2, None)

        with (
            torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled),
        ):
            res = task.quantize(blocksize=8)
            assert torch.is_autocast_enabled("cpu") is enabled
            assert torch.is_autocast_enabled("cuda") is enabled

        assert state["failed"] is True
        assert "cpu" in state["devices"]
        if method == "qqq":
            return (res[0], res[1], res[2], res[3], res[5], res[6], res[7], res[8])
        return (res[0], res[1], res[2], res[3], res[5], res[6], res[7])

    _assert_bit_equal(run(True), run(False), label=f"cpu_retry/{method}")


def test_capture_conformance_catches_narrowed_first_product(monkeypatch):
    # 1. GPTQ unchunked first-batch product narrowed via matmul instead of torch.mm(..., out=xtx).
    weight, x1, x2, _n1, _n2 = _make_problem("cpu")
    base_task = _build_gptq(weight)
    base_task.add_batch(x1, None)
    base_task.add_batch(x2, None)
    base_h = base_task.finalize_hessian().clone()

    orig_compute = GPTQ.compute_hessian_xtx

    def narrowed_first_xtx(self, matrix, out=None, row_weights=None):
        if out is None:
            return (matrix.float().T @ matrix.float()).float()
        return orig_compute(self, matrix, out=out, row_weights=row_weights)

    monkeypatch.setattr(GPTQ, "compute_hessian_xtx", narrowed_first_xtx)
    mutated_task = _build_gptq(weight)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mutated_task.add_batch(x1, None)
    mutated_task.add_batch(x2, None)
    mutated_h = mutated_task.finalize_hessian().clone()
    with pytest.raises(AssertionError):
        _assert_bit_equal(mutated_h, base_h, label="narrowed_gptq_first_product")

    # 2. QQQ GSQ calibration moments with native_correction_precision disabled.
    base_hq, base_cross, _ = qqq_calibration_moments(x1, teacher_inputs=x1 + 0.05)
    monkeypatch.setattr(gsq_qqq_mod, "native_correction_precision", lambda *a, **kw: contextlib.nullcontext())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bad_hq, bad_cross, _ = qqq_calibration_moments(x1, teacher_inputs=x1 + 0.05)
    with pytest.raises(AssertionError):
        _assert_bit_equal((bad_hq, bad_cross), (base_hq, base_cross), label="narrowed_qqq_moments")


def test_solve_conformance_catches_narrowed_solve(monkeypatch):
    weight, x1, x2, n1, n2 = _make_problem("cpu")

    def null_guard(*_args, **_kwargs):
        return contextlib.nullcontext()

    # 1. GPTAQ solve without native_correction_precision under solve-only BF16 autocast.
    def run_gptaq(enabled: bool):
        task = _build_gptaq(weight, n1, n2)
        task.add_batch(x1, None, batch_index=0)
        task.add_batch(x2, None, batch_index=1)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            res = task.quantize(blocksize=8)
        return (res[0], res[1], res[2], res[3], res[5])

    gptaq_base = run_gptaq(False)
    monkeypatch.setattr(gptaq_mod, "native_correction_precision", null_guard)
    with pytest.raises(AssertionError):
        _assert_bit_equal(run_gptaq(True), gptaq_base, label="narrowed_gptaq_solve")

    # 2. FOEM solve without native_correction_precision under solve-only BF16 autocast.
    def run_foem(enabled: bool):
        task = _build_foem(weight, n1, n2)
        task.add_batch(x1, None, batch_index=0)
        task.add_batch(x2, None, batch_index=1)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            res = task.quantize(blocksize=8)
        return (res[0], res[1], res[2], res[3], res[5])

    foem_base = run_foem(False)
    monkeypatch.setattr(foem_mod, "native_correction_precision", null_guard)
    with pytest.raises(AssertionError):
        _assert_bit_equal(run_foem(True), foem_base, label="narrowed_foem_solve")

    # 3. QQQ GSQ refine_qqq_codes without native_correction_precision under BF16 autocast.
    rows, width = 5, 8
    generator = torch.Generator().manual_seed(9750)
    target = torch.randn(rows, width, generator=generator) * 0.35 + 0.125
    hessian = torch.randn(16, width, generator=generator) * 0.4 + 1.0625
    hessian = hessian.T @ hessian
    cross = torch.randn(width, width, generator=generator) * 0.08
    codes = torch.full((rows, width), 8, dtype=torch.int32)
    scales = torch.full((rows, 1), 0.25)
    config = GSQConfig(enabled=True, steps=4, candidates=4)

    base_qqq = refine_qqq_codes(
        codes, scales, target=target, group_size=-1, hessian=hessian, cross_moment=cross, config=config
    )
    monkeypatch.setattr(gsq_qqq_mod, "native_correction_precision", null_guard)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bad_qqq = refine_qqq_codes(
            codes, scales, target=target, group_size=-1, hessian=hessian, cross_moment=cross, config=config
        )
    with pytest.raises(AssertionError):
        _assert_bit_equal(bad_qqq, base_qqq, label="narrowed_qqq_gsq_solve")

    # 4. GPTQ refine_gptq_scalar without native_correction_precision under BF16 autocast.
    gsq_cfg = GSQConfig(enabled=True, steps=3, candidates=5, learn_scales=True)

    def run_gptq_gsq(enabled: bool):
        task = _build_gptq(weight, gsq=gsq_cfg)
        task.add_batch(x1, None)
        task.add_batch(x2, None)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            res = task.quantize(blocksize=8)
        return (res[0], res[1], res[2], task.gsq_diagnostics["before"], task.gsq_diagnostics["after"])

    gptq_base = run_gptq_gsq(False)
    monkeypatch.setattr(gptq_mod, "native_correction_precision", null_guard)
    with pytest.raises(AssertionError):
        _assert_bit_equal(run_gptq_gsq(True), gptq_base, label="narrowed_gptq_gsq_solve")
