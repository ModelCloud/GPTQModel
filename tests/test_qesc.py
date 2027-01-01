# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room QESC router calibration tests."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import FORMAT, METHOD, QuantizeConfig


def _qesc():
    from gptqmodel.quantization import qesc

    return qesc


def test_qesc_config_requires_explicit_teacher_top_k():
    with pytest.raises(ValueError, match="qesc_top_k"):
        QuantizeConfig(method="qesc")
    cfg = QuantizeConfig(method="qesc", qesc_top_k=4, qesc_steps=20, bits=4, group_size=16)
    assert cfg.method == METHOD.QESC
    assert cfg.format == FORMAT.GPTQ
    assert cfg.export_quant_method() == METHOD.GPTQ
    assert cfg.qesc_top_k == 4
    payload = cfg.to_dict()
    assert payload["method"] == "qesc"
    assert payload["quant_method"] == "gptq"
    restored = QuantizeConfig.from_quant_config(payload)
    assert restored.qesc_top_k == 4
    assert restored.qesc_steps == 20


def test_qesc_router_oracle_hand_fixture():
    qesc = _qesc()
    X = torch.eye(2, dtype=torch.float64)
    Xq = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64))
    W0 = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    T = X @ W0.T
    W, loss = qesc.qesc_calibrate_router(
        T, Xq, W0, top_k=1, steps=1, variant="frozen_teacher"
    )
    assert loss.item() == pytest.approx(0.5, abs=1e-12)
    expected = torch.tensor([[2.0, 0.0], [0.0, 0.6]], dtype=torch.float64)
    torch.testing.assert_close(W, expected, atol=1e-12, rtol=1e-12)


def test_qesc_ties_resolve_by_lower_expert_index():
    qesc = _qesc()
    logits = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    values, indices = qesc.qesc_teacher_mask(logits, top_k=1)
    assert indices.tolist() == [[0]]
    assert values.tolist() == [[1.0]]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="requires Apple MPS"
            ),
        ),
    ],
)
def test_qesc_direct_and_precomputed_paths_agree_on_adjacent_fp64_values(device):
    qesc = _qesc()
    adjacent = math.nextafter(1.0, 2.0)
    teacher_device = "cpu" if device == "mps" else device
    logits = torch.tensor([[1.0, adjacent]], dtype=torch.float64, device=teacher_device)
    student = torch.ones(1, 1, device=device)
    weight = torch.zeros(2, 1, device=device)

    values, indices = qesc.qesc_teacher_mask(logits, top_k=1)
    assert values.dtype is torch.float64
    assert indices.tolist() == [[1]]

    direct_w, direct_loss = qesc.qesc_calibrate_router(
        logits, student, weight, top_k=1, steps=1
    )
    cached_w, cached_loss = qesc.qesc_calibrate_router(
        None,
        student,
        weight,
        top_k=1,
        steps=1,
        teacher_top_values=values,
        teacher_top_indices=indices,
    )
    assert direct_w[0].abs().sum().item() == 0
    assert direct_w[1].abs().sum().item() > 0
    assert direct_w.device.type == device
    assert direct_w.dtype == weight.dtype
    assert torch.equal(direct_w, cached_w)
    assert torch.equal(direct_loss, cached_loss)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qesc_direct_and_precomputed_paths_agree_on_exact_fp64_ties(device):
    qesc = _qesc()
    logits = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64, device=device)
    student = torch.ones(1, 1, device=device)
    weight = torch.zeros(3, 1, device=device)

    values, indices = qesc.qesc_teacher_mask(logits, top_k=2)
    assert indices.tolist() == [[0, 1]]

    direct_w, direct_loss = qesc.qesc_calibrate_router(
        logits, student, weight, top_k=2, steps=1
    )
    cached_w, cached_loss = qesc.qesc_calibrate_router(
        None,
        student,
        weight,
        top_k=2,
        steps=1,
        teacher_top_values=values,
        teacher_top_indices=indices,
    )
    assert direct_w[0].abs().sum().item() > 0
    assert direct_w[1].abs().sum().item() > 0
    assert direct_w[2].abs().sum().item() == 0
    assert torch.equal(direct_w, cached_w)
    assert torch.equal(direct_loss, cached_loss)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qesc_direct_and_precomputed_paths_agree_across_mask_chunks(device, monkeypatch):
    qesc = _qesc()
    monkeypatch.setattr(qesc, "_QESC_MASK_CHUNK_ELEMENTS", 1024, raising=False)
    adjacent = math.nextafter(1.0, 2.0)
    rows = 1025
    boundary_rows = [0, 511, 512, 1023, 1024]
    logits = torch.ones(rows, 2, dtype=torch.float64, device=device)
    for row in boundary_rows:
        logits[row, 1] = adjacent
    student = torch.ones(rows, 1, device=device)
    weight = torch.zeros(2, 1, device=device)

    values, indices = qesc.qesc_teacher_mask(logits, 1)
    expected_indices = torch.zeros((rows, 1), dtype=torch.int64, device=device)
    expected_indices[boundary_rows, 0] = 1
    assert torch.equal(indices, expected_indices)

    direct_w, direct_loss = qesc.qesc_calibrate_router(
        logits, student, weight, top_k=1, steps=1
    )
    cached_w, cached_loss = qesc.qesc_calibrate_router(
        None,
        student,
        weight,
        top_k=1,
        steps=1,
        teacher_top_values=values,
        teacher_top_indices=indices,
    )
    assert torch.equal(direct_w, cached_w)
    assert torch.equal(direct_loss, cached_loss)
    expected_weight = torch.tensor(
        [[(rows - len(boundary_rows)) / rows], [len(boundary_rows) / rows]],
        dtype=torch.float32,
        device=device,
    )
    torch.testing.assert_close(direct_w, expected_weight, atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qesc_teacher_value_conversion_preserves_finite_checks(device):
    qesc = _qesc()
    student = torch.ones(1, 1, device=device)
    weight = torch.zeros(2, 1, device=device)
    logits = torch.tensor([[1e300, 1.0]], dtype=torch.float64, device=device)
    with pytest.raises(ValueError, match="non-finite"):
        qesc.qesc_calibrate_router(logits, student, weight, top_k=1, steps=1)

    values = torch.tensor([[1e300]], dtype=torch.float64, device=device)
    indices = torch.tensor([[0]], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="non-finite"):
        qesc.qesc_calibrate_router(
            None,
            student,
            weight,
            top_k=1,
            steps=1,
            teacher_top_values=values,
            teacher_top_indices=indices,
        )


def test_qesc_batch_slices_preserve_fp64_teacher_ranking(monkeypatch):
    qesc = _qesc()
    monkeypatch.setattr(qesc, "_QESC_INPUT_CHUNK_ELEMENTS", 1024, raising=False)
    monkeypatch.setattr(qesc, "_QESC_MASK_CHUNK_ELEMENTS", 1024, raising=False)
    adjacent = math.nextafter(1.0, 2.0)
    rows = 1025
    logits = torch.ones(rows, 2, dtype=torch.float64)
    logits[0, 1] = adjacent
    logits[512, 1] = adjacent
    logits[1024, 1] = adjacent
    student = torch.linspace(0.5, 1.5, rows, dtype=torch.float64).unsqueeze(-1)
    weight = torch.zeros(2, 1, dtype=torch.float64)

    expected_w, expected_loss = qesc.qesc_calibrate_router(
        logits, student, weight, top_k=1, steps=2
    )
    boundaries = [0, 300, 700, rows]
    batches = [
        {
            "student_inputs": student[start:stop],
            "teacher_logits": logits[start:stop],
        }
        for start, stop in zip(boundaries, boundaries[1:])
    ]
    actual_w, actual_loss = qesc.qesc_calibrate_from_batches(
        batches, torch.nn.Parameter(weight), top_k=1, steps=2
    )
    assert torch.equal(actual_w, expected_w)
    assert torch.equal(actual_loss, expected_loss)
    assert actual_w[0].item() > actual_w[1].item()
    assert actual_w.grad_fn is None


def test_qesc_fp64_teacher_ranks_before_mps_transfer():
    class EmulateMPSWithoutFP64(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            device = kwargs.get("device")
            if device is not None and device.type == "mps":
                assert kwargs["dtype"] != torch.float64, "MPS cannot receive FP64 tensors"
                kwargs = {**kwargs, "device": torch.device("cpu")}
            return func(*args, **kwargs)

    qesc = _qesc()
    logits = torch.tensor([[1.0, math.nextafter(1.0, 2.0)]], dtype=torch.float64)
    with EmulateMPSWithoutFP64():
        values, indices = qesc._teacher_mask_from_logits(
            logits, top_k=1, device=torch.device("mps"), dtype=torch.float32
        )
    assert indices.tolist() == [[1]]
    assert values.dtype == torch.float32
    assert values.tolist() == [[1.0]]


def test_qesc_zero_student_input_stops_without_update():
    qesc = _qesc()
    W0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    Xq = torch.zeros(2, 2, dtype=torch.float32)
    T = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    W, loss = qesc.qesc_calibrate_router(T, Xq, W0, top_k=1, steps=20)
    assert torch.equal(W, W0)
    assert torch.isfinite(loss)


def test_qesc_shared_control_can_reach_zero_loss():
    qesc = _qesc()
    X = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    Xq = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    W0 = torch.zeros(2, 2, dtype=torch.float32)
    T = X @ W0.T
    W, loss = qesc.qesc_calibrate_router(
        T, Xq, W0, top_k=1, steps=20, variant="shared_w", teacher_inputs=X
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-8)
    torch.testing.assert_close(W, W0, atol=1e-8, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_qesc_solve_ignores_autocast(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm is required")
    xq = torch.tensor([[1.0625]], device=device)
    initial = torch.tensor([[1.0625]], device=device)
    teacher = torch.tensor([[1.0]], device=device)
    expected = teacher / xq
    with torch.autocast(device, dtype=torch.bfloat16):
        updated, loss = _qesc().qesc_calibrate_router(teacher, xq, initial, top_k=1, steps=1)
        assert torch.is_autocast_enabled(device)
    torch.testing.assert_close(updated, expected, atol=1e-7, rtol=0)
    torch.testing.assert_close(loss, (xq * initial - teacher).square().squeeze(), atol=1e-7, rtol=0)


def test_qesc_does_not_write_a_router_update_that_overflows_storage():
    router = nn.Linear(1, 1, bias=False, dtype=torch.float16)
    with torch.no_grad():
        router.weight.fill_(1)
    inputs = torch.tensor([[0.5]])
    teacher = {"logits": torch.tensor([[40000.0]])}
    with pytest.raises(ValueError, match="non-finite"):
        _qesc().apply_router_calibration(router, teacher, inputs, top_k=1, steps=1)
    torch.testing.assert_close(router.weight, torch.ones_like(router.weight))

    teacher["logits"].fill_(30000)
    _qesc().apply_router_calibration(router, teacher, inputs, top_k=1, steps=1)
    torch.testing.assert_close(router.weight, torch.full_like(router.weight, 60000))


def test_qesc_shared_control_uses_the_input_difference_for_its_step_size():
    x = torch.tensor([[-1.0]])
    xq = torch.tensor([[1.0]])
    weight = torch.ones(1, 1)
    updated, loss = _qesc().qesc_calibrate_router(
        x @ weight.T, xq, weight, top_k=1, steps=1, variant="shared_w", teacher_inputs=x
    )
    torch.testing.assert_close(loss, torch.tensor(4.0))
    torch.testing.assert_close(updated, torch.zeros_like(weight))


def test_qesc_gradient_matches_finite_difference():
    qesc = _qesc()
    torch.manual_seed(0)
    n_rows, experts, hidden, top_k = 4, 3, 5, 2
    X = torch.randn(n_rows, hidden, dtype=torch.float64)
    Xq = torch.randn(n_rows, hidden, dtype=torch.float64)
    W0 = torch.randn(experts, hidden, dtype=torch.float64)
    T = X @ W0.T
    W1, _ = qesc.qesc_calibrate_router(T, Xq, W0, top_k=top_k, steps=1)
    alpha = (n_rows * top_k) / (2.0 * Xq.square().sum().item())
    analytic = (W0 - W1) / alpha

    top_values, top_indices = qesc.qesc_teacher_mask(T, top_k)
    delta = torch.zeros_like(T)
    delta.scatter_(-1, top_indices, (Xq @ W0.T).gather(-1, top_indices) - top_values)
    grad = (delta.T @ Xq) * (2.0 / (n_rows * top_k))
    torch.testing.assert_close(analytic, grad, atol=1e-10, rtol=1e-10)

    def loss(W):
        selected = (Xq @ W.T).gather(-1, top_indices)
        return ((selected - top_values) ** 2).sum() / (n_rows * top_k)

    eps = 1e-6
    numeric = torch.zeros_like(W0)
    for i in range(experts):
        for j in range(hidden):
            plus = W0.clone()
            minus = W0.clone()
            plus[i, j] += eps
            minus[i, j] -= eps
            numeric[i, j] = (loss(plus) - loss(minus)) / (2 * eps)
    torch.testing.assert_close(grad, numeric, atol=1e-7, rtol=1e-6)


def test_qesc_full_k_equals_full_mse_and_unselected_rows_stay():
    qesc = _qesc()
    torch.manual_seed(1)
    X = torch.randn(3, 4, dtype=torch.float64)
    Xq = torch.randn(3, 4, dtype=torch.float64)
    W0 = torch.randn(4, 4, dtype=torch.float64)
    T = X @ W0.T
    W_full, loss_full = qesc.qesc_calibrate_router(T, Xq, W0, top_k=4, steps=1)
    expected_loss = ((Xq @ W0.T - T) ** 2).mean()
    assert loss_full.item() == pytest.approx(expected_loss.item(), abs=1e-12)
    expected_grad = 2.0 * ((Xq @ W0.T - T).T @ Xq) / (3 * 4)
    alpha = (3 * 4) / (2.0 * Xq.square().sum().item())
    torch.testing.assert_close((W0 - W_full) / alpha, expected_grad, atol=1e-10, rtol=1e-10)

    # Top-k=1 on a 4-expert router leaves at least one row untouched.
    W_one, _ = qesc.qesc_calibrate_router(T, Xq, W0, top_k=1, steps=1)
    changed = (W_one - W0).abs().sum(dim=1) > 0
    assert changed.sum().item() < 4


def test_qesc_returns_original_dtype_and_validates_inputs():
    qesc = _qesc()
    W0 = torch.randn(3, 4, dtype=torch.bfloat16)
    Xq = torch.randn(2, 4, dtype=torch.float32)
    T = torch.randn(2, 3, dtype=torch.float32)
    W, _ = qesc.qesc_calibrate_router(T, Xq, W0, top_k=2, steps=1)
    assert W.dtype is torch.bfloat16 and W.shape == W0.shape
    with pytest.raises(ValueError, match="exceeds"):
        qesc.qesc_teacher_mask(torch.randn(2, 3), top_k=4)
    with pytest.raises(ValueError, match="non-finite"):
        qesc.qesc_calibrate_router(
            torch.tensor([[float("nan"), 0.0]]), torch.randn(1, 2), torch.randn(2, 2), top_k=1
        )
    with pytest.raises(ValueError, match="zero token rows"):
        qesc.qesc_calibrate_router(
            torch.empty(0, 2), torch.empty(0, 2), torch.randn(2, 2), top_k=1
        )


def test_qesc_fp64_ties_select_lower_indices():
    qesc = _qesc()
    logits = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64)
    values, indices = qesc.qesc_teacher_mask(logits, top_k=1)
    assert values.dtype is torch.float64
    assert indices.tolist() == [[0]]


def test_qesc_find_routers_includes_named_linear_routers_only():
    from gptqmodel.quantization.qesc import find_routers

    class _Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(4, 8)

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(4, 3)
            self.experts = nn.ModuleList([_Expert()])

    model = _Model()
    found = [name for name, _ in find_routers(model)]
    assert found == ["router"]


def test_qesc_config_validation():
    from gptqmodel.quantization.config import (
        ExpertsRoutingBypass,
        ExpertsRoutingOverride,
        MoEConfig,
        QescConfig,
        SmootherConfig,
    )

    with pytest.raises(ValueError, match="qesc_top_k"):
        QescConfig()
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="qesc_top_k"):
            QescConfig(qesc_top_k=bad)
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="qesc_steps"):
            QescConfig(qesc_top_k=4, qesc_steps=bad)
    with pytest.raises(ValueError, match="qesc_variant"):
        QescConfig(qesc_top_k=4, qesc_variant="shared_w")
    with pytest.raises(ValueError, match="desc_act"):
        QescConfig(qesc_top_k=4, desc_act=True)
    with pytest.raises(ValueError, match="activation"):
        QescConfig(qesc_top_k=4, activation="w4afp8")
    with pytest.raises(ValueError, match="rotation"):
        QescConfig(qesc_top_k=4, rotation="hadamard")
    with pytest.raises((TypeError, ValueError), match="preprocessors"):
        QescConfig(qesc_top_k=4, preprocessors=[SmootherConfig()])
    for routing in (ExpertsRoutingBypass(), ExpertsRoutingOverride()):
        with pytest.raises(ValueError, match="MoE routing"):
            QescConfig(qesc_top_k=4, moe=MoEConfig(routing=routing))
    cfg = QescConfig(qesc_top_k=4, offload=OffloadConfig(enabled=True), auto_forward_data_parallel=True)
    assert cfg.offload.enabled is False
    assert cfg.auto_forward_data_parallel is False
    cfg = QescConfig(qesc_top_k=2, group_size=16)
    assert cfg.act_group_aware is True


def test_qesc_config_dynamic_overrides_are_restricted():
    from gptqmodel.quantization.config import QescConfig

    cfg = QescConfig(
        qesc_top_k=4,
        dynamic={"model.layers.0.*": {"bits": 4, "group_size": 16, "desc_act": False}},
    )
    assert cfg.dynamic["model.layers.0.*"]["bits"] == 4
    with pytest.raises(ValueError, match="desc_act"):
        QescConfig(qesc_top_k=2, dynamic={"model.layers.0.*": {"desc_act": True}})
    for rule in (
        {"activation": "w4afp8"},
        {"true_sequential": False},
        {"qesc_top_k": 8},
    ):
        with pytest.raises(ValueError, match="dynamic overrides"):
            QescConfig(qesc_top_k=2, dynamic={"model.layers.0.*": rule})
    with pytest.raises(TypeError, match="unknown .*offload"):
        QescConfig(qesc_top_k=2, dynamic={"model.layers.0.*": {"offload": OffloadConfig(enabled=True)}})


@pytest.mark.parametrize("backend", ["auto", "torch"])
@pytest.mark.parametrize("checkpoint_format", [FORMAT.GPTQ, FORMAT.GPTQ_V2])
def test_qesc_kernel_backend_aliases_to_gptq(backend, checkpoint_format):
    from gptqmodel.utils.backend import normalize_backend
    from gptqmodel.utils.importer import hf_select_quant_linear_v2, select_quant_linear

    assert normalize_backend(backend, quant_method=METHOD.QESC) == normalize_backend(
        backend, quant_method=METHOD.GPTQ
    )
    options = {
        "bits": 4,
        "group_size": 16,
        "desc_act": False,
        "sym": True,
        "backend": backend,
        "format": checkpoint_format,
        "pack": False,
        "in_features": 128,
        "out_features": 128,
    }
    assert select_quant_linear(
        device=torch.device("cpu"), quant_method=METHOD.QESC, **options
    ) is select_quant_linear(device=torch.device("cpu"), quant_method=METHOD.GPTQ, **options)
    assert hf_select_quant_linear_v2(
        quant_method="qesc", **options
    ) is hf_select_quant_linear_v2(quant_method="gptq", **options)


def _tiny_qwen3_moe_dir(root: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
    from gptqmodel.models.ports.runtime import TokenizersBackend

    config = Qwen3MoeConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen3MoeForCausalLM(config)
    model.save(root)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2, "[EOS]": 3}
    vocab.update({f"tok{i}": i for i in range(4, 64)})
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    backend = TokenizersBackend(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    backend.save(root)
    return root


def _qesc_calibration():
    ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
    padded = torch.tensor([[1, 3, 4, 5, 6, 0, 0, 0]], dtype=torch.long)
    return [
        {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
        {
            "input_ids": padded,
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]]),
        },
    ]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_qesc_tiny_moe_end_to_end_roundtrip(tmp_path: Path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm is required")
    from gptqmodel import BACKEND, GPTQModel, PlacementConfig
    from gptqmodel import QuantizeConfig as PublicQuantizeConfig
    from gptqmodel.quantization.config import (
        CalibrationConfig,
        QuantizeEmbed,
        SinkTokenPolicy,
    )

    model_dir = _tiny_qwen3_moe_dir(tmp_path / "native")
    backend = BACKEND.GPTQ_TORCH
    qcfg = PublicQuantizeConfig(
        method=METHOD.QESC,
        bits=4,
        group_size=16,
        desc_act=False,
        placement=PlacementConfig(device=device),
        qesc_top_k=3,
        qesc_steps=2,
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(model_dir), quantization=qcfg, backend=backend)
    router = model.model.model.layers[0].mlp.router
    before = router.weight.detach().clone()
    bad_cfg = PublicQuantizeConfig(
        method=METHOD.QESC,
        bits=4,
        group_size=16,
        desc_act=False,
        placement=PlacementConfig(device=device),
        qesc_top_k=3,
        qesc_steps=2,
        true_sequential=False,
        offload=OffloadConfig(enabled=False),
    )
    bad_model = GPTQModel.load(str(model_dir), quantization=bad_cfg, backend=backend)
    with pytest.raises(ValueError, match="true_sequential"):
        bad_model.quantize(
            CalibrationConfig(dataset=_qesc_calibration(), batch_size=1, min_length=1, attention_sink=()),
            backend=backend,
        )
    with pytest.raises(NotImplementedError, match="embed"):
        model.quantize(
            CalibrationConfig(dataset=_qesc_calibration(), batch_size=1, min_length=1, attention_sink=()),
            embed=QuantizeEmbed.OUTPUT,
            backend=backend,
        )
    with pytest.raises(ValueError, match="attention-sink"):
        model.quantize(
            CalibrationConfig(
                dataset=_qesc_calibration(),
                batch_size=1,
                min_length=1,
                attention_sink=(SinkTokenPolicy(token_id=1, exclude=True),),
            ),
            backend=backend,
        )
    with torch.autocast(device, dtype=torch.bfloat16):
        model.quantize(
            CalibrationConfig(dataset=_qesc_calibration(), batch_size=1, min_length=1, attention_sink=()),
            backend=backend,
        )
        assert torch.is_autocast_enabled(device)
    assert model.quantized
    assert model.quantize_config.method == METHOD.QESC
    assert model.quantize_config.qesc_top_k == 3
    after = model.model.model.layers[0].mlp.router.weight.detach()
    assert after.dtype == before.dtype and after.shape == before.shape
    assert not torch.equal(after, before), "QESC router calibration did not update router weights"
    assert not hasattr(model.model, "_qesc_teacher_cache")
    with pytest.raises(NotImplementedError, match="requantize"):
        model.requantize(
            CalibrationConfig(dataset=_qesc_calibration(), batch_size=1, min_length=1, attention_sink=()),
            embed=QuantizeEmbed.OUTPUT,
            backend=backend,
        )

    saved = tmp_path / "saved"
    model.save(str(saved))
    from gptqmodel.weight_loader import safe_open

    with safe_open(str(saved / "model.safetensors"), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        router_key = "model.layers.0.mlp.router.weight"
        assert router_key in keys
        assert not any("teacher" in key.lower() or "qesc" in key.lower() for key in keys)
        assert torch.equal(handle.get_tensor(router_key), after.cpu())
    reloaded = GPTQModel.load(str(saved), backend=backend, placement=PlacementConfig(device=device))
    assert reloaded.quantize_config.method == METHOD.QESC
    assert reloaded.quantize_config.qesc_top_k == 3
    assert reloaded.quantize_config.qesc_steps == 2
    reloaded_router = reloaded.model.model.layers[0].mlp.router
    assert torch.equal(reloaded_router.weight.cpu(), after.cpu())
    ids = torch.tensor([[1, 3, 4, 5]], dtype=torch.long, device=reloaded_router.weight.device)
    out = reloaded.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=2, do_sample=False)
    assert out.shape == (1, 6)
