# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import threading
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file as save_safetensors_file
from torch import nn

import gptqmodel.looper.exllamav3_processor as processor_module
from gptqmodel.looper.exllamav3_processor import EXL3Processor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.utils.exl3_capture_frontier import EXL3CaptureRecord
from gptqmodel.utils.exl3_inline_mixed import INLINE_MIXED_META_KEY, InlineMixedPolicy
from gptqmodel.utils.exl3_projection_checkpoint import CHECKPOINT_CONTRACT
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


class _Capture:
    def __init__(self, module: NamedModule, hessian: torch.Tensor) -> None:
        self.module = module
        self.H = hessian
        self.nsamples = 1024
        self._device_hessian_partials = {}
        self._device_sample_counts = {}
        self._hessian_dirty = False
        self._final_hessian_device_hint = None
        self.clone_devices = []

    def finalize_hessian(self, target_device=None):
        self.H = self.H.to(target_device)
        return self.H

    def clone_module(self, copy=True, device=None):
        self.clone_devices.append(torch.device(device))
        return self.module.module.weight.detach().to(device=device, copy=copy).float()

    def free(self):
        self.H = None

    def _release_deferred_hessian_sources(self):
        # #4837: the processor drains the deferred per-device Hessian partials
        # after finalization.  This double keeps no partials.
        pass


def test_base_inline_policy_leaves_mtp_projection_uniform_k3(tmp_path) -> None:
    policy = InlineMixedPolicy(
        namespace="base",
        base_bits=3,
        upgrade_bits=4,
        extra_bits=Fraction(1, 4),
        projection_ratio=(3, 5, 8),
        tier_plan_root=tmp_path / "tier-plans",
        logical_layer_start=3,
        logical_layer_count=42,
    )
    processor = EXL3Processor.__new__(EXL3Processor)
    processor.qcfg = SimpleNamespace(
        meta={
            INLINE_MIXED_META_KEY: {
                **policy.policy_body,
                "tier_plan_root": str(policy.tier_plan_root),
            }
        }
    )
    processor._remote_client_for_run = lambda _provenance: None
    observed = {}

    def observe_process(**kwargs):
        observed.update(kwargs)
        return "uniform-mtp"

    processor._process_on_slot = observe_process
    module = NamedModule(
        nn.Linear(2, 2, bias=False),
        "mlp.experts.0.gate_proj",
        "mtp.0.mlp.experts.0.gate_proj",
        0,
    )

    assert processor.process(module) == "uniform-mtp"
    assert observed["bits_override"] is None
    assert observed["inline_context"] is None
    assert observed["defer_stats"] is False


def _processor_and_module(
    root: Path,
    weight: torch.Tensor,
    hessian: torch.Tensor,
) -> tuple[EXL3Processor, NamedModule]:
    linear = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16, device="cuda:0")
    linear.weight.data.copy_(weight)
    module = NamedModule(
        linear,
        "mlp.experts.31.gate_proj",
        "model.layers.7.mlp.experts.31.gate_proj",
        7,
    )
    processor = EXL3Processor.__new__(EXL3Processor)
    processor.qcfg = SimpleNamespace(
        meta={
            "ds4rt_error_ledger": {
                "family_join": {"source_revision": "test-source"},
                "run": {
                    "projection_checkpoint": {
                        "contract": CHECKPOINT_CONTRACT,
                        "root": str(root),
                    }
                },
            }
        },
        dynamic=None,
    )
    processor.tasks = {
        module.name: {
            "capture": _Capture(module, hessian.clone()),
            "qcfg": SimpleNamespace(
                head_bits=None,
                runtime_bits=2,
                out_scales="auto",
                codebook="mcg",
            ),
        }
    }
    processor.lm_head_name = "lm_head"
    processor.error_journal_path = str(root.parent / "error-journal.jsonl")
    processor._stats_lock = threading.Lock()
    processor.durations = []
    processor.avg_losses = []
    processor.module_names = []
    processor.log = []
    processor.draw_progress = lambda *args, **kwargs: None
    processor.formatted_fwd_time = lambda: "0.000"
    processor.device_memory_report = lambda: "test"
    processor.log_new_row = lambda *args, **kwargs: None
    return processor, module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="EXL3 requires CUDA")
def test_process_resumes_from_packed_checkpoint_without_requantizing(
    tmp_path,
    monkeypatch,
) -> None:
    torch.manual_seed(787)
    weight = (torch.randn((128, 128), dtype=torch.float32, device="cuda:0") * 0.02).to(
        torch.bfloat16
    )
    activations = torch.randn((1024, 128), dtype=torch.float32, device="cuda:0")
    hessian = (2.0 / activations.shape[0]) * activations.T @ activations
    checkpoint_root = tmp_path / "projection-checkpoints"

    first_processor, first_module = _processor_and_module(
        checkpoint_root,
        weight,
        hessian,
    )
    original_quantize_exl3 = processor_module.quantize_exl3
    quant_lock_observations = []

    def observe_device_trellis_lock(*args, **kwargs):
        lock = first_processor._distributed_local_quant_lock(torch.device("cuda:0"))
        quant_lock_observations.append(lock.locked())
        return original_quantize_exl3(*args, **kwargs)

    monkeypatch.setattr(
        processor_module,
        "quantize_exl3",
        observe_device_trellis_lock,
    )
    first_processor.process(first_module)
    assert first_module.module.weight.is_meta
    first_processor.prepare_runtime_weight_for_forward(
        module=first_module,
        target_device=torch.device("cuda:0"),
    )
    assert quant_lock_observations == [True]
    first_replay_weight = first_module.module.weight.detach().cpu().clone()
    assert first_processor.log[-1]["exl3_projection_checkpoint_hit"] is False
    assert len(list(checkpoint_root.rglob("*.json"))) == 1
    assert len(list(checkpoint_root.rglob("*.safetensors"))) == 1

    second_processor, second_module = _processor_and_module(
        checkpoint_root,
        weight,
        hessian,
    )
    frontier_root = tmp_path / "capture-frontier"
    frontier_root.mkdir()
    frontier_payload = frontier_root / "expert-31-gate.safetensors"
    save_safetensors_file({"H": hessian.cpu()}, frontier_payload)
    second_capture = second_processor.tasks[second_module.name]["capture"]
    second_capture.H = None
    second_processor.tasks[second_module.name]["capture_frontier_record"] = (
        EXL3CaptureRecord(
            module=second_module.full_name,
            path=frontier_payload,
            payload={
                "tensor": {
                    "dtype": "torch.float32",
                    "shape": [128, 128],
                    "bytes": 128 * 128 * 4,
                }
            },
            sample_count=1024,
            route_evidence=None,
        )
    )
    configure_kernel(KernelConfig(exl3_capture_frontier=str(frontier_root)))

    def fail_requantization(*args, **kwargs):
        raise AssertionError("checkpoint hit attempted to run trellis quantization")

    monkeypatch.setattr(processor_module, "quantize_exl3", fail_requantization)
    second_processor.process(second_module)
    assert second_module.module.weight.is_meta
    second_processor.prepare_runtime_weight_for_forward(
        module=second_module,
        target_device=torch.device("cuda:0"),
    )
    assert second_capture.clone_devices == [torch.device("cpu")]
    assert second_processor.log[-1]["exl3_projection_checkpoint_hit"] is True
    assert torch.equal(
        second_module.module.weight.detach().cpu().view(torch.int16),
        first_replay_weight.view(torch.int16),
    )


def test_capture_memory_summary_attributes_cache_and_model() -> None:
    processor = EXL3Processor.__new__(EXL3Processor)
    shared = torch.zeros(8, dtype=torch.float32)
    position_ids = torch.zeros(3, dtype=torch.int64)
    processor.inputs_cache = SimpleNamespace(
        layer_inputs=[[shared]],
        layer_input_kwargs=[{"alias": shared[:4]}],
        position_ids=[position_ids],
        attention_masks=[],
    )
    processor.tasks = {}

    model_root = nn.Module()
    model_root.register_parameter(
        "weight", nn.Parameter(torch.zeros(5, dtype=torch.bfloat16))
    )
    model_root.register_buffer("deferred", torch.empty(7, device="meta"))
    model = SimpleNamespace(model=model_root)

    summary = processor.capture_memory_summary(model=model)
    assert summary["process_rss_bytes"] > 0
    assert summary["input_cache_tensor_count"] == 3
    assert summary["input_cache_storage_count"] == 2
    assert summary["input_cache_host_bytes"] == (
        shared.untyped_storage().nbytes()
        + position_ids.untyped_storage().nbytes()
    )
    assert summary["model_tensor_count"] == 2
    assert summary["model_storage_count"] == 1
    assert summary["model_meta_tensor_count"] == 1
    assert summary["model_host_bytes"] == 5 * torch.bfloat16.itemsize


def test_capture_memory_limit_trims_only_unallocated_cuda_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = EXL3Processor.__new__(EXL3Processor)
    before = {
        "process_rss_bytes": 100,
        "cuda_devices": {
            "cuda:0": {"allocated_bytes": 70, "reserved_bytes": 95},
            "cuda:1": {"allocated_bytes": 75, "reserved_bytes": 80},
        },
    }
    after = {
        "process_rss_bytes": 100,
        "cuda_devices": {
            "cuda:0": {"allocated_bytes": 70, "reserved_bytes": 93},
            "cuda:1": {"allocated_bytes": 75, "reserved_bytes": 77},
        },
    }
    summaries = iter((before, after))
    contexts: list[str] = []
    trims: list[bool] = []

    def log_summary(context: str):
        contexts.append(context)
        return next(summaries)

    processor.log_capture_memory_summary = log_summary
    configure_kernel(
        KernelConfig(
            exl3_host_rss_limit_bytes=200,
            exl3_cuda_allocation_limit_bytes=90,
        )
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: trims.append(True))

    result = processor._enforce_capture_memory_limits(context="batch-64")

    assert result is after
    assert trims == [True]
    assert contexts == ["batch-64", "batch-64-after-cache-trim"]


def test_runtime_reconstruction_is_deferred_and_shares_the_device_trellis_lock(
    monkeypatch,
) -> None:
    processor = EXL3Processor.__new__(EXL3Processor)
    processor._stats_lock = threading.Lock()
    processor._distributed_local_quant_locks = {}
    linear = nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
    module = NamedModule(
        linear,
        "mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.gate_proj",
        0,
    )
    module.state["quant_source_module"] = nn.Linear(
        2, 3, bias=False, dtype=torch.bfloat16
    )
    device = torch.device("cpu")
    observed = []

    def reconstruct(_out_tensors, *, device, dtype):
        lock = processor._distributed_local_quant_lock(torch.device(device))
        observed.append((lock.locked(), dtype))
        return torch.arange(6, dtype=torch.float32).reshape(2, 3)

    monkeypatch.setattr(processor_module, "reconstruct_exl3_tensors", reconstruct)
    packed = {
        "trellis": torch.zeros(1),
        "suh": torch.zeros(1),
        "svh": torch.zeros(1),
    }
    module.state.update(packed)
    processor._stage_runtime_weight(
        module=module,
        out_tensors=packed,
        target_device=device,
    )

    assert observed == []
    assert module.module.weight.is_meta
    processor.prepare_runtime_weight_for_forward(
        module=module,
        target_device=device,
    )
    assert observed == [(True, torch.bfloat16)]
    assert torch.equal(
        module.module.weight.detach(),
        torch.arange(6, dtype=torch.float32).reshape(2, 3).T.to(torch.bfloat16),
    )
    assert module.module.weight.device.type == "cpu"
    assert "quant_source_module" not in module.state


def test_terminal_layer_finalization_does_not_reconstruct_deferred_weight(
    monkeypatch,
) -> None:
    processor = EXL3Processor.__new__(EXL3Processor)
    processor.qcfg = SimpleNamespace()
    processor._stats_lock = threading.Lock()
    linear = nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
    module = NamedModule(
        linear,
        "mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.gate_proj",
        0,
    )
    packed = {
        "trellis": torch.zeros(1),
        "suh": torch.zeros(1),
        "svh": torch.zeros(1),
    }
    module.state.update(packed)
    processor._stage_runtime_weight(
        module=module,
        out_tensors=packed,
        target_device=torch.device("cpu"),
    )

    assert module.module.weight.is_meta
    processor.prepare_layer_post_quantize(
        model=SimpleNamespace(),
        layer_module=nn.Module(),
        layer_index=0,
        processed_modules={module.name: module},
        is_lm_head_module=False,
    )

    assert module.module.weight.device.type == "cpu"
    assert module.module.weight.numel() == 0
    assert "exl3_deferred_runtime_weight" not in module.state
    assert module.state["exl3_deferred_finalize_weight"] == {
        "dtype": "torch.bfloat16",
        "shape": [3, 2],
        "requires_grad": True,
    }

    finalized = []

    def create_packed(**kwargs):
        finalized.append(kwargs)
        return nn.Identity()

    monkeypatch.setattr(processor_module, "create_exllamav3_module", create_packed)
    processor.submodule_finalize(module, SimpleNamespace(model=nn.Module()))

    assert len(finalized) == 1
    assert set(finalized[0]["tensors"]) == set(packed)
    assert "exl3_deferred_finalize_weight" not in module.state
    assert not hasattr(module.module, "weight")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_runtime_reconstruction_retains_no_dense_weight_until_forward(
    monkeypatch,
) -> None:
    processor = EXL3Processor.__new__(EXL3Processor)
    processor._stats_lock = threading.Lock()
    processor._distributed_local_quant_locks = {}
    device = torch.device("cuda:0")
    module = NamedModule(
        nn.Linear(2, 3, bias=False, dtype=torch.bfloat16, device=device),
        "mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.gate_proj",
        0,
    )
    module.state["quant_source_module"] = nn.Linear(
        2, 3, bias=False, dtype=torch.bfloat16
    )

    def reconstruct(_out_tensors, *, device, dtype):
        assert processor._distributed_local_quant_lock(
            torch.device(device)
        ).locked()
        assert dtype == torch.bfloat16
        return torch.arange(
            6, dtype=torch.float32, device=device
        ).reshape(2, 3)

    monkeypatch.setattr(processor_module, "reconstruct_exl3_tensors", reconstruct)
    packed = {
        "trellis": torch.zeros(1),
        "suh": torch.zeros(1),
        "svh": torch.zeros(1),
    }
    module.state.update(packed)
    processor._stage_runtime_weight(
        module=module,
        out_tensors=packed,
        target_device=device,
    )

    assert module.module.weight.is_meta
    assert "quant_source_module" not in module.state
    processor.prepare_runtime_weight_for_forward(
        module=module,
        target_device=device,
    )

    assert module.module.weight.device == device
    assert torch.equal(
        module.module.weight.detach(),
        torch.arange(6, dtype=torch.float32, device=device)
        .reshape(2, 3)
        .T.to(torch.bfloat16),
    )
    assert "exl3_deferred_runtime_weight" not in module.state
