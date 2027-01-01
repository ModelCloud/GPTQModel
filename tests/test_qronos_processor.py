# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Processor, native capture, checkpoint and solver integration for Qronos."""

import threading
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel import BACKEND, OffloadConfig
from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY, NativeProcessor
from gptqmodel.models.quantization_run_plan import ProcessorStep, QuantizationRunPlan
from gptqmodel.quantization import gptq as gptq_mod
from gptqmodel.quantization import qronos as qronos_mod
from gptqmodel.quantization.config import (
    FORMAT,
    CalibrationConfig,
    GPTQConfig,
    QronosConfig,
)
from gptqmodel.quantization.gar import (
    compose_final_perm,
    compute_global_perm,
    compute_local_perms,
    extend_perm_with_tail,
)
from gptqmodel.quantization.qronos import Qronos


def _named_linear(name="proj", in_features=8, out_features=4):
    return NamedModule(
        nn.Linear(in_features, out_features, bias=False),
        name=name,
        full_name=f"model.layers.0.{name}",
        layer_index=0,
    )


def _config(**kwargs):
    options = {
        "bits": 4,
        "group_size": 8,
        "offload": OffloadConfig(enabled=False),
        "qronos": QronosConfig(damp_alpha=1e-5, power_iterations=30, device="cpu"),
    }
    options.update(kwargs)
    return GPTQConfig(**options)


def test_processor_selects_qronos_task():
    config = _config()
    processor = GPTQProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig()
    )
    named = _named_linear()
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, torch.randn(4, 8))]
    processor.preprocess(named)

    task = processor.tasks[named.name]
    assert type(task) is Qronos
    assert task._use_native_delta is True
    assert processor.name() == "qronos"
    task.free()


def test_processor_uses_qronos_without_native_entries_as_plain_solver():
    config = _config()
    processor = GPTQProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig()
    )
    named = _named_linear()
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    processor.preprocess(named)
    task = processor.tasks[named.name]
    assert type(task) is Qronos
    assert task._use_native_delta is False
    task.free()


def test_clone_config_applies_dynamic_qronos_override():
    layer = "model.layers.0.self_attn.q_proj"
    config = _config(dynamic={layer: {"qronos": {"damp_alpha": 0.2, "device": "cpu"}}})
    clone = clone_gptq_config_for_module(config, layer)
    assert isinstance(clone.qronos, QronosConfig)
    assert clone.qronos.damp_alpha == pytest.approx(0.2)
    assert clone.qronos.device == "cpu"
    assert config.qronos.damp_alpha == pytest.approx(1e-5)


def test_qronos_run_plan_includes_native_capture_step():
    config = _config()
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTQ,
        pack_backend=BACKEND.TORCH,
        loop_backend=BACKEND.TORCH,
        batch_size=1,
        needs_lora=False,
    )
    assert ProcessorStep.NATIVE in plan.processors

    dynamic_only = _config(
        qronos=None,
        dynamic={"model.layers.0.proj": {"qronos": True}},
    )
    dynamic_plan = QuantizationRunPlan.build(
        dynamic_only,
        format_code=FORMAT.GPTQ,
        pack_backend=BACKEND.TORCH,
        loop_backend=BACKEND.TORCH,
        batch_size=1,
        needs_lora=False,
    )
    assert ProcessorStep.NATIVE in dynamic_plan.processors


def test_native_capture_records_per_sample_entries_for_qronos():
    config = _config()
    processor = NativeProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig(batch_size=2)
    )
    named = _named_linear()
    processor.preprocess(named)
    assert processor._native_per_sample is True
    assert processor._native_devices[named.name] == "cpu"

    processor._mask_tls = threading.local()
    processor._mask_tls.value = torch.tensor(
        [[True, True, False], [True, False, False]]
    )
    processor._set_current_batch_index(0)
    hook = processor.pre_process_fwd_hook(named.name)
    activation = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
    hook(named.module, (activation,), None)
    processor.process(named)

    entries = named.state[NATIVE_INPUTS_STATE_KEY]
    assert len(entries) == 2
    batch_index, tensor = entries[0]
    assert batch_index == 0
    torch.testing.assert_close(tensor, activation[0, :2])


def test_native_capture_uses_qronos_staging_device():
    config = _config(qronos=QronosConfig(damp_alpha=1e-5, device="cpu"))
    processor = NativeProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig(batch_size=1)
    )
    named = _named_linear()
    processor.preprocess(named)
    assert processor._native_devices[named.name] == "cpu"


def test_checkpoint_resume_rejects_qronos():
    config = _config(offload=OffloadConfig(enabled=True), true_sequential=True)
    model = SimpleNamespace(
        quantize_config=config,
        model=SimpleNamespace(config=SimpleNamespace(model_type="llama")),
    )
    with pytest.raises(NotImplementedError, match="checkpoint"):
        validate_checkpoint_support(model)


def _run_qronos_task(
    *,
    native,
    damp_alpha=None,
    blocksize=4,
    group_size=-1,
    desc_act=False,
    act_group_aware=False,
    static_groups=False,
    device="cpu",
    capture_device=None,
    weight=None,
    x=None,
    free=True,
    return_task=False,
):
    generator = torch.Generator().manual_seed(101)
    layer = nn.Linear(8, 4, bias=False, dtype=torch.float32).to(device)
    if weight is None:
        with torch.no_grad():
            layer.weight.copy_(torch.randn((4, 8), generator=generator).to(device))
    else:
        with torch.no_grad():
            layer.weight.copy_(weight.to(device))
    original = layer.weight.detach().clone()
    named = NamedModule(
        layer, name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    if x is None:
        x = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    x = x.to(capture_device or device)
    if native is not None:
        named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native.to(x.device))]
    qcfg = GPTQConfig(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=desc_act,
        act_group_aware=act_group_aware,
        static_groups=static_groups,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
        qronos=QronosConfig(damp_alpha=damp_alpha, device=device),
    )
    task = Qronos(named, qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(x, None, batch_index=0)
    result = task.quantize(blocksize=blocksize)
    if free:
        task.free()
    if return_task:
        return result, original, task
    return result, original


def test_qronos_task_uses_native_delta_and_clears_auxiliary_state():
    generator = torch.Generator().manual_seed(202)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    plain, original = _run_qronos_task(native=None, damp_alpha=0.0)
    mismatched, _ = _run_qronos_task(native=native, damp_alpha=0.0)
    assert mismatched[0].shape == plain[0].shape
    assert mismatched[1].shape == plain[1].shape
    assert mismatched[2].shape == plain[2].shape
    assert not torch.equal(mismatched[0], plain[0])
    # The live module weight and the returned weight layout are untouched.
    assert mismatched[0].shape == original.shape

    _, _, task = _run_qronos_task(
        native=native,
        damp_alpha=0.0,
        free=False,
        return_task=True,
    )
    assert task.dXXT is None
    assert getattr(task, "H", None) is None
    task.free()


def test_qronos_without_mismatch_matches_plain_gptq_codes():
    from gptqmodel.quantization.gptq import GPTQ

    generator = torch.Generator().manual_seed(303)
    layer = nn.Linear(8, 4, bias=False, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(torch.randn((4, 8), generator=generator))
    named = NamedModule(
        layer, name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    x = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    common = {
        "bits": 4,
        "group_size": -1,
        "sym": True,
        "desc_act": False,
        "act_group_aware": False,
        "damp_percent": 0.05,
        "damp_auto_increment": 0.0,
        "fallback": None,
        "mse": 0,
        "offload": OffloadConfig(enabled=False),
    }
    plain_task = GPTQ(named, qcfg=GPTQConfig(**common))
    plain_task.quantizer.configure(perchannel=True)
    plain_task.add_batch(x, None)
    plain = plain_task.quantize(blocksize=4)
    plain_task.free()

    qronos_task = Qronos(
        named, qcfg=GPTQConfig(**common, qronos=QronosConfig(damp_alpha=None, device="cpu"))
    )
    qronos_task.quantizer.configure(perchannel=True)
    qronos_task.add_batch(x, None)
    qronos = qronos_task.quantize(blocksize=4)
    qronos_task.free()

    for index in (1, 2, 3):
        assert torch.equal(qronos[index], plain[index])
    torch.testing.assert_close(qronos[0], plain[0], atol=1e-5, rtol=0)
    assert qronos[5] == pytest.approx(plain[5], rel=1e-5, abs=1e-7)
    assert qronos[6] == pytest.approx(plain[6], rel=1e-6, abs=1e-8)


def test_qronos_task_uses_transposed_native_cross_term():
    layer = nn.Linear(2, 1, bias=False, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.2, 0.4]], dtype=torch.float32))
    named = NamedModule(
        layer, name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    replay = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    native = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float32)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native)]
    qcfg = GPTQConfig(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
        qronos=QronosConfig(damp_alpha=0.0, device="cpu"),
    )
    task = Qronos(named, qcfg)
    task.quantizer.configure(perchannel=True)
    task.add_batch(replay, None, batch_index=0)
    result = task.quantize(blocksize=2)

    # For A=I and X=[[1,1],[0,1]], A^T(X-A) = [[0,1],[0,0]].
    # The first column's continuous target is w0 + w1 = 0.6, while
    # reading the untransposed GPTAQ matrix would give w0 = 0.2.
    expected_arg = torch.tensor([0.6], dtype=torch.float32)
    wrong_arg = torch.tensor([0.2], dtype=torch.float32)
    expected_q = task.quantizer.quantize(expected_arg.unsqueeze(1)).flatten()
    wrong_q = task.quantizer.quantize(wrong_arg.unsqueeze(1)).flatten()
    assert not torch.equal(expected_q, wrong_q)
    torch.testing.assert_close(result[0][:, 0], expected_q)
    task.free()


@pytest.mark.parametrize("blocksize", [1, 2, 3, 4, 8, 16])
def test_qronos_task_is_block_size_invariant(blocksize, monkeypatch):
    generator = torch.Generator().manual_seed(505)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)

    def run(size):
        return _run_qronos_task(
            native=native, damp_alpha=0.0, blocksize=size
        )[0]

    baseline = run(4)
    # Force multiple output-row tiles even for the tiny calibration layer.
    monkeypatch.setattr(qronos_mod, "_TAIL_TILE_ELEMENTS", 10)
    result = run(blocksize)
    for index in (0, 1, 2, 3):
        assert torch.equal(result[index], baseline[index])


@pytest.mark.parametrize(
    "group_size,desc_act",
    [(-1, True), (4, False), (4, True)],
    ids=["desc-only", "group-only", "group-and-desc"],
)
def test_qronos_task_grouped_and_act_ordered(group_size, desc_act):
    generator = torch.Generator().manual_seed(606)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)

    result, original = _run_qronos_task(
        native=native,
        damp_alpha=0.0,
        blocksize=2,
        group_size=group_size,
        desc_act=desc_act,
    )
    assert result[0].shape == original.shape
    assert torch.isfinite(result[0]).all()
    assert result[1].shape[-1] == (1 if group_size == -1 else 2)


@pytest.mark.parametrize("ordering", ["desc", "act_group"])
def test_qronos_task_permutation_matches_prepermuted_inputs(ordering):
    generator = torch.Generator().manual_seed(707)
    weight = torch.randn((4, 8), generator=generator, dtype=torch.float32)
    x = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    group_size = 4
    diag_h = (x.T @ x).diagonal()
    if ordering == "desc":
        perm = torch.argsort(diag_h, descending=True, stable=True)
    else:
        local_perms, local_values = compute_local_perms(
            diag_h, group_size, return_values=True
        )
        global_perm = compute_global_perm(
            diag_h, group_size, precomputed_values=local_values
        )
        perm = extend_perm_with_tail(
            compose_final_perm(local_perms, global_perm, group_size), 8
        )

    ordered, _ = _run_qronos_task(
        native=native,
        damp_alpha=0.0,
        blocksize=2,
        group_size=group_size,
        desc_act=ordering == "desc",
        act_group_aware=ordering == "act_group",
        weight=weight,
        x=x,
    )
    prepermuted, _ = _run_qronos_task(
        native=native[:, perm],
        damp_alpha=0.0,
        blocksize=2,
        group_size=group_size,
        weight=weight[:, perm],
        x=x[:, perm],
    )
    torch.testing.assert_close(
        ordered[0][:, perm], prepermuted[0], atol=1e-5, rtol=0
    )


def test_qronos_task_static_groups_with_activation_ordering():
    generator = torch.Generator().manual_seed(808)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    result, original = _run_qronos_task(
        native=native,
        damp_alpha=0.0,
        blocksize=2,
        group_size=4,
        desc_act=True,
        static_groups=True,
    )
    assert result[0].shape == original.shape
    assert torch.isfinite(result[0]).all()


def test_qronos_task_neutralizes_dead_column():
    generator = torch.Generator().manual_seed(909)
    weight = torch.randn((4, 8), generator=generator, dtype=torch.float32)
    x = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    x[:, 0] = 0.0
    result, _ = _run_qronos_task(
        native=native,
        damp_alpha=0.0,
        blocksize=4,
        weight=weight,
        x=x,
    )
    assert torch.equal(result[0][:, 0], torch.zeros(4))


def test_qronos_zero_samples_falls_back_without_error():
    layer = nn.Linear(8, 4, bias=False, dtype=torch.float32)
    named = NamedModule(
        layer, name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    qcfg = GPTQConfig(
        bits=4,
        group_size=-1,
        sym=True,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
        qronos=QronosConfig(damp_alpha=0.0, device="cpu"),
    )
    task = Qronos(named, qcfg)
    task.quantizer.configure(perchannel=True)
    result = task.quantize(blocksize=4)
    assert result[0].shape == layer.weight.shape
    assert torch.isfinite(result[0]).all()
    task.free()


def test_qronos_spectral_damping_uses_alpha_times_spectral_norm():
    named = NamedModule(
        nn.Linear(6, 2, bias=False, dtype=torch.float32),
        name="proj",
        full_name="model.layers.0.proj",
        layer_index=0,
    )

    qcfg = GPTQConfig(
        bits=4,
        group_size=-1,
        damp_percent=0.05,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        qronos=QronosConfig(damp_alpha=2e-4, power_iterations=30, device="cpu"),
    )
    task = Qronos(named, qcfg)
    generator = torch.Generator().manual_seed(707)
    matrix = torch.randn((6, 6), generator=generator, dtype=torch.float32)

    hessian = matrix @ matrix.T
    expected_sigma = torch.linalg.eigvalsh(hessian.double())[-1].item()
    expected_damp = float(
        2e-4 * expected_sigma / hessian.diagonal().mean().item()
    )
    factor, used_damp = task.hessian_inverse(hessian.clone())
    assert used_damp == pytest.approx(expected_damp, rel=1e-6)
    assert task._qronos_spectral_norm == pytest.approx(expected_sigma, rel=1e-6)
    assert task._qronos_damping_lambda == pytest.approx(2e-4 * expected_sigma, rel=1e-6)
    damped = hessian + used_damp * hessian.diagonal().mean() * torch.eye(6)
    torch.testing.assert_close(factor.T @ factor, torch.linalg.inv(damped), atol=1e-4, rtol=1e-4)
    task.free()


def test_qronos_task_uses_spectral_damping_end_to_end():
    generator = torch.Generator().manual_seed(909)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    result, _, task = _run_qronos_task(
        native=native,
        damp_alpha=2e-4,
        blocksize=4,
        free=False,
        return_task=True,
    )
    assert task._qronos_spectral_norm > 0.0
    assert task._qronos_damping_lambda > 0.0
    assert torch.isfinite(result[0]).all()
    task.free()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
def test_qronos_task_accelerator_matches_cpu_codes():
    generator = torch.Generator().manual_seed(808)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32).to(
        "cuda:0"
    )
    cpu_result, _ = _run_qronos_task(
        native=native.cpu(), damp_alpha=0.0, blocksize=4, device="cpu"
    )
    accelerator_result, _ = _run_qronos_task(
        native=native, damp_alpha=0.0, blocksize=4, device="cuda:0"
    )
    for index in (0, 1, 2, 3):
        assert torch.equal(cpu_result[index], accelerator_result[index].cpu())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two accelerators required")
@pytest.mark.parametrize("desc_act", [False, True])
def test_qronos_moves_native_delta_with_hessian(desc_act):
    generator = torch.Generator().manual_seed(808)
    native = torch.randn((12, 8), generator=generator)
    expected, _ = _run_qronos_task(native=native, damp_alpha=0.0, desc_act=desc_act)
    actual, _ = _run_qronos_task(
        native=native, damp_alpha=0.0, desc_act=desc_act,
        device="cuda:1", capture_device="cuda:0",
    )
    assert actual[0].device == torch.device("cuda:1")
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        assert torch.equal(actual_tensor.cpu(), expected_tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
def test_qronos_cuda_hessian_oom_retries_on_host(monkeypatch):
    generator = torch.Generator().manual_seed(909)
    native = torch.randn((12, 8), generator=generator, dtype=torch.float32)
    reference, _ = _run_qronos_task(
        native=native, damp_alpha=0.0, blocksize=4, device="cpu"
    )

    real_dispatch = gptq_mod.linalg_dispatch
    state = {"failed": False}

    def flaky(name, *args, **kwargs):
        if name == "cholesky_ex" and args[0].is_cuda and not state["failed"]:
            state["failed"] = True
            raise RuntimeError(
                "hipsolver error: HIPSOLVER_STATUS_ALLOC_FAILED, "
                "when calling `hipsolverDnSpotrf(...)`"
            )
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(gptq_mod, "linalg_dispatch", flaky)
    result, _ = _run_qronos_task(
        native=native.to("cuda:0"),
        damp_alpha=0.0,
        blocksize=4,
        device="cuda:0",
    )
    assert state["failed"] is True
    for index in (0, 1, 2, 3):
        assert torch.equal(result[index].cpu(), reference[index].cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
def test_qronos_tail_retry_restores_partially_updated_weight(monkeypatch):
    native = torch.randn((12, 8), generator=torch.Generator().manual_seed(909))
    expected, _ = _run_qronos_task(native=native, damp_alpha=0.0)
    correct_tail = qronos_mod._correct_tail
    cuda_tiles = 0

    def fail_second_tile(weight, error, delta, factor):
        nonlocal cuda_tiles
        if weight.is_cuda:
            cuda_tiles += 1
            if cuda_tiles == 2:
                raise torch.OutOfMemoryError("injected Qronos tail update OOM")
        return correct_tail(weight, error, delta, factor)

    monkeypatch.setattr(qronos_mod, "_TAIL_TILE_ELEMENTS", 10)
    monkeypatch.setattr(qronos_mod, "_correct_tail", fail_second_tile)
    actual, _ = _run_qronos_task(native=native, device="cuda:0", damp_alpha=0.0)

    assert cuda_tiles == 2
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(actual_tensor.cpu(), expected_tensor, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
@pytest.mark.parametrize("ordering", ["desc_act", "act_group_aware"])
def test_qronos_permutation_oom_retries_on_host(monkeypatch, ordering):
    native = torch.randn((12, 8), generator=torch.Generator().manual_seed(909))
    options = {"group_size": 4, ordering: True}
    expected, _ = _run_qronos_task(
        native=native, damp_alpha=0.0, capture_device="cuda:0", **options
    )
    gather = gptq_mod.gather_symmetric_permutation
    accelerator_gathers = 0

    def fail_native_delta_gather(matrix, permutation):
        nonlocal accelerator_gathers
        if matrix.is_cuda:
            accelerator_gathers += 1
            if accelerator_gathers == 2:
                raise torch.OutOfMemoryError("injected native correction permutation OOM")
        return gather(matrix, permutation)

    monkeypatch.setattr(gptq_mod, "gather_symmetric_permutation", fail_native_delta_gather)
    actual, _ = _run_qronos_task(native=native, damp_alpha=0.0, device="cuda:0", **options)
    assert accelerator_gathers == 2
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        assert torch.equal(actual_tensor.cpu(), expected_tensor)
