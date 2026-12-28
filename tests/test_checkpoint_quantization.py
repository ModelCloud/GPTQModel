# SPDX-License-Identifier: Apache-2.0
"""Real two-layer quantization equivalence; no replay of completed layers."""

import functools
import json
import os
import signal
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from test_tiny_moe_quant_smoke import _build_calibration_dataset, _build_local_tokenizer
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from gptqmodel import BACKEND, CalibrationConfig, CheckpointConfig, GPTQModel, QuantizeConfig
from gptqmodel.looper.checkpoint import CheckpointExtension, CheckpointStopped
from gptqmodel.looper.gptq_checkpoint import (
    GPTQCheckpointAdapter,
    _checkpoint_quantization_identity,
)
from gptqmodel.quantization.config import ExpertsRoutingOverride, MoEConfig


FAMILIES = ["llama", "qwen3_moe", "qwen2_tied", "qwen2_untied"]


def build_native_model(family: str, config_args: dict, moe_intermediate_size: int):
    """Tiny two-layer model for the family under test.

    ``qwen2_tied`` and ``qwen2_untied`` differ only in whether the embedding and
    lm_head share storage - the case where a resumed run has to re-tie weights
    to match an uninterrupted one.
    """
    if family == "llama":
        return LlamaForCausalLM(LlamaConfig(**config_args))
    if family == "qwen3_moe":
        return Qwen3MoeForCausalLM(
            Qwen3MoeConfig(
                **config_args,
                moe_intermediate_size=moe_intermediate_size,
                num_experts=4,
                num_experts_per_tok=2,
            )
        )
    if family in {"qwen2_tied", "qwen2_untied"}:
        return Qwen2ForCausalLM(
            Qwen2Config(
                **config_args,
                tie_word_embeddings=family == "qwen2_tied",
            )
        )
    raise AssertionError(f"unknown family: {family}")


def assert_identical_tensors(expected, actual):
    assert expected.keys() == actual.keys()
    for name, tensor in expected.items():
        assert (
            tensor.shape == actual[name].shape and tensor.dtype == actual[name].dtype
        ), name
        # Compare exact element bits, including signed zero.
        assert torch.equal(
            tensor.contiguous().reshape(-1).view(torch.uint8),
            actual[name].contiguous().reshape(-1).view(torch.uint8),
        ), name


def run_guarded_driver(command, *, tmp_path, mode, timeout, visible_devices=None):
    stdout_path = tmp_path / f"{mode}.stdout.log"
    stderr_path = tmp_path / f"{mode}.stderr.log"
    repo_root = str(Path(__file__).resolve().parents[1])
    pythonpath = os.environ.get("PYTHONPATH")
    env = {
        **os.environ,
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.pathsep.join((repo_root, pythonpath)) if pythonpath else repo_root,
    }
    if visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices
    command = list(command)
    # Keep the driver directory (tests/) off sys.path: executing the driver by
    # filename would otherwise let tests/kernels shadow the installed kernels
    # package that Transformers imports. The repository root stays importable
    # through PYTHONPATH above.
    if command and command[0] == sys.executable and command[1:2] != ["-P"]:
        command = [command[0], "-P", *command[1:]]
    # Files preserve diagnostics on timeout and avoid inherited pipe writers
    # keeping communicate() alive after a hostile kill of the driver.
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            command,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            env=env,
        )
        try:
            returncode = process.wait(timeout=timeout)
        finally:
            # Only this test-owned session: also clean up forkserver children.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return subprocess.CompletedProcess(
        command, returncode, stdout_path.read_bytes(), stderr_path.read_bytes()
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "mode",
    [
        "kill-before",
        "kill-after",
        "error",
        "int",
        "term",
        "kill-hessian",
        "kill-hessian-early",
    ],
)
def test_subprocess_recovery(
    tmp_path,
    family,
    mode,
    device="cpu",
    required_gpus=0,
    eora=False,
    method="gptq",
    format=None,
    driver_args=(),
    native_model=None,
):
    torch.manual_seed(1234)
    native = tmp_path / "native"
    args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    # LLM-AWQ only accepts group_size=128 and requires every in_features to be
    # divisible by it, so the 64-wide attention fixture cannot be quantized.
    if method in {"qqq", "exl3"} or format in {"gemv_fast", "llm-awq"}:
        args.update(hidden_size=128, intermediate_size=256)
    model = build_native_model(
        family,
        args,
        moe_intermediate_size=128
        if method in {"qqq", "exl3"}
        else 64
        if method == "awq"
        else 32,
    )
    if method in {"awq", "qqq", "paro", "exl3"}:
        model.half()
    if native_model is None:
        model.save_pretrained(native)
        _build_local_tokenizer(native)
    else:
        native = Path(native_model)
    driver = Path(__file__).with_name("checkpoint_quantization_driver.py")
    audit = mode.startswith("kill-hessian")
    visible_devices = None
    if device.startswith("cuda") and not required_gpus:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        entries = visible.split(",") if visible else [
            str(index) for index in range(torch.cuda.device_count())
        ]
        device_index = torch.device(device).index or 0
        if device_index < len(entries):
            visible_devices = entries[device_index]

    def run(mode, expected):
        output = tmp_path / mode
        result = run_guarded_driver(
            [
                sys.executable,
                str(driver),
                "--model",
                str(native),
                "--checkpoint",
                str(tmp_path / "checkpoints"),
                "--output",
                str(output),
                "--mode",
                mode,
                "--device",
                device,
                "--require-gpus",
                str(required_gpus),
                "--method",
                method,
                *(["--audit-hessians"] if audit else []),
                *(["--eora"] if eora else []),
                *(["--format", format] if format else []),
                *driver_args,
            ],
            tmp_path=tmp_path,
            mode=mode,
            timeout=600 if native_model else 120,
            visible_devices=visible_devices,
        )
        assert result.returncode == expected, (
            result.stdout.decode()[-10000:] + result.stderr.decode()[-10000:]
        )
        return result, output

    reference, baseline_path = run("baseline", 0)
    interrupted, _ = run(
        mode,
        74 if mode == "error" else 75 if mode in {"int", "term"} else -signal.SIGKILL,
    )
    if audit:
        root = tmp_path / "checkpoints"
        current = json.loads((root / "CURRENT").read_text())
        manifest = json.loads(
            (root / "objects" / current["generations"][0]).read_text()
        )
        assert manifest["cursor"] == 1  # Layer 1's partial work never became resumable.
    result, resumed_path = run("run", 0)
    assert b"CHECKPOINT_BOUNDARY 0" not in result.stdout
    assert b"CHECKPOINT_BOUNDARY 1" in result.stdout
    baseline = load_file(baseline_path / "model.safetensors")
    resumed = load_file(resumed_path / "model.safetensors")
    assert_identical_tensors(baseline, resumed)
    if eora:
        baseline_adapters = load_file(baseline_path / "adapter_model.safetensors")
        resumed_adapters = load_file(resumed_path / "adapter_model.safetensors")
        assert baseline_adapters
        assert_identical_tensors(baseline_adapters, resumed_adapters)
    if required_gpus:

        def placements(output):
            decoder = json.JSONDecoder()
            return {
                record["name"]: record["device"]
                for line in output.decode().splitlines()
                if "QUANT_DEVICE " in line
                for record, _ in [decoder.raw_decode(line.split("QUANT_DEVICE ", 1)[1])]
            }

        reference_devices = placements(reference.stdout)
        resumed_devices = placements(result.stdout)
        assert set(resumed_devices.values()) == {
            f"cuda:{index}" for index in range(required_gpus)
        }
        assert resumed_devices == {
            name: device
            for name, device in reference_devices.items()
            if ".layers.0." not in name
        }
        root = tmp_path / "checkpoints"
        current = json.loads((root / "CURRENT").read_text())
        manifest = json.loads(
            (root / "objects" / current["generations"][0]).read_text()
        )
        assert manifest["identity"]["device_topology"]["gpu_count"] == required_gpus
        decoder = json.JSONDecoder()
        telemetry = [
            decoder.raw_decode(line.split("CHECKPOINT_TELEMETRY ", 1)[1])[0]
            for line in result.stdout.decode().splitlines()
            if "CHECKPOINT_TELEMETRY " in line
        ]
        names = [record["event"] for record in telemetry]
        assert names.index("checkpoint_topology_validated") < names.index(
            "checkpoint_tensor_restored"
        )
        assert names.index("checkpoint_rng_restored") < names.index(
            "checkpoint_restore_complete"
        )
        for event in [
            "checkpoint_tensor_restored",
            "checkpoint_execution_restored",
            "checkpoint_rng_restored",
        ]:
            records = [record for record in telemetry if record["event"] == event]
            assert records and all(record["matched"] for record in records)
        execution = next(
            record
            for record in telemetry
            if record["event"] == "checkpoint_execution_restored"
        )
        assert execution["expected"] == execution["actual"]
        adapter = next(
            record
            for record in telemetry
            if record["event"] == "checkpoint_adapter_restored"
        )
        # Restored packed modules are file-backed by their checkpoint
        # artifact: real CPU tensors whose storage is the file on disk.
        assert adapter["packed_tensor_devices"] == ["cpu"]
        assert adapter["packed_storage"] == "disk"
        assert adapter["cuda_rng_indices"] == list(range(required_gpus))
    if audit:

        def events(output):
            decoder = json.JSONDecoder()
            return [
                decoder.raw_decode(line.split("HESSIAN_AUDIT ", 1)[1])[0]
                for line in output.decode().splitlines()
                if "HESSIAN_AUDIT " in line
            ]

        expected = [
            event
            for event in events(reference.stdout)
            if ".layers.0." not in event["name"]
        ]
        actual = events(result.stdout)
        assert actual and all(".layers.0." not in event["name"] for event in actual)
        # Compare the full set/multiplicity of task initializations and input
        # batches, plus sample counts and exact pre-quantization Hessian hashes.
        def canonical(records):
            return sorted(
                    json.dumps(event, sort_keys=True) for event in records
                )
        assert canonical(actual) == canonical(expected)
        killed = [
            event for event in events(interrupted.stdout) if event["event"] == "kill"
        ]
        assert len(killed) == 1 and killed[0]["fwd_counter"] >= 2
        assert killed[0]["nsamples"] > 0 and killed[0]["partial_hashes"]
        assert any(
            event["event"] == "final" and event["name"] == killed[0]["name"]
            for event in actual
        )
        if mode == "kill-hessian":
            assert any(
                event["event"] == "final" and ".layers.1." in event["name"]
                for event in events(interrupted.stdout)
            ), "kill must follow already-quantized subsets"
        assert any(
            event["event"] == "fresh"
            and event["name"] == killed[0]["name"]
            and event["nsamples"] == event["fwd_counter"] == 0
            for event in actual
        )


def test_subprocess_signal_handler_survives_native_clobber(tmp_path):
    torch.manual_seed(1234)
    native = tmp_path / "native"
    model = build_native_model(
        "llama",
        {
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "vocab_size": 128,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        moe_intermediate_size=32,
    )
    model.save_pretrained(native)
    _build_local_tokenizer(native)
    driver = Path(__file__).with_name("checkpoint_quantization_driver.py")
    result = run_guarded_driver(
        [
            sys.executable,
            str(driver),
            "--model",
            str(native),
            "--checkpoint",
            str(tmp_path / "checkpoints"),
            "--output",
            str(tmp_path / "output"),
            "--mode",
            "term-clobber",
            "--method",
            "gptq",
        ],
        tmp_path=tmp_path,
        mode="term-clobber",
        timeout=120,
    )
    assert result.returncode == 75, (
        result.stdout.decode()[-10000:] + result.stderr.decode()[-10000:]
    )
    assert b"CHECKPOINT_BOUNDARY 0" in result.stdout


@pytest.mark.parametrize(
    ("family", "g2ptq"),
    [pytest.param(family, None, id=family) for family in FAMILIES]
    + [pytest.param("llama", True, id="llama-g2ptq")],
)
def test_quantized_tensors_equal_after_resume(tmp_path, monkeypatch, family, g2ptq):
    torch.manual_seed(1234)
    native = tmp_path / "native"
    config_args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    native_model = build_native_model(family, config_args, moe_intermediate_size=32)
    native_model.save_pretrained(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)

    def run(output, checkpoint):
        torch.manual_seed(6789)
        config = QuantizeConfig(
            bits=4,
            group_size=32,
            g2ptq=g2ptq,
            desc_act=False,
            device="cpu",
            offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / f"offload-{output}"),
            moe=MoEConfig(routing=ExpertsRoutingOverride())
            if family == "qwen3_moe"
            else None,
        )
        model = GPTQModel.load(
            str(native), quant=config, backend=BACKEND.TORCH
        )
        model.quantize(
            CalibrationConfig(
                dataset=calibration,
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
            checkpoint=checkpoint,
        )
        model.save(tmp_path / output)
        return load_file(tmp_path / output / "model.safetensors")

    baseline = run("baseline", None)
    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    checkpoint = CheckpointConfig(tmp_path / "checkpoints")
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("interrupted", checkpoint)
    restored = []
    original_restore = GPTQCheckpointAdapter.restore

    def restore(adapter, state, artifacts):
        original_restore(adapter, state, artifacts)
        restored.extend(artifacts)
        # Restored packed modules are file-backed by their checkpoint artifact:
        # real tensors (no meta placeholder, no offload hook) whose checkpoint
        # view equals the artifact exactly -- read independently here.
        for name, path in artifacts.items():
            module = adapter.model.model.get_submodule(name)
            assert getattr(module, "_hf_hook", None) is None
            expected = load_file(str(path))
            state = module.state_dict()
            assert set(state) == set(expected)
            for key, tensor in state.items():
                assert not tensor.is_meta
                assert tensor.dtype == expected[key].dtype and torch.equal(tensor, expected[key]), (name, key)

    monkeypatch.setattr(GPTQCheckpointAdapter, "restore", restore)
    resumed = run("resumed", checkpoint)
    assert restored and all("layers.0." in name for name in restored)
    completed = run("completed", checkpoint)
    assert_identical_tensors(baseline, resumed)
    assert_identical_tensors(baseline, completed)


def test_dynamic_quantized_tensors_equal_after_resume(tmp_path, monkeypatch):
    torch.manual_seed(1234)
    native = tmp_path / "native"
    config_args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    native_model = build_native_model("llama", config_args, moe_intermediate_size=32)
    native_model.save_pretrained(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)

    def run(output, checkpoint):
        torch.manual_seed(6789)
        config = QuantizeConfig(
            bits=4,
            group_size=32,
            desc_act=False,
            device="cpu",
            offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / f"offload-{output}"),
            dynamic={
                r"+:^model\.layers\.0\.self_attn\.q$": {
                    "bits": 8,
                },
                r"-:^model\.layers\.1\.": {},
            },
        )
        model = GPTQModel.load(
            str(native), quant=config, backend=BACKEND.TORCH
        )
        model.quantize(
            CalibrationConfig(
                dataset=calibration,
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
            checkpoint=checkpoint,
        )
        model.save(tmp_path / output)
        return load_file(tmp_path / output / "model.safetensors")

    baseline = run("dynamic-baseline", None)
    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    checkpoint = CheckpointConfig(tmp_path / "dynamic-checkpoints")
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("dynamic-interrupted", checkpoint)

    resumed = run("dynamic-resumed", checkpoint)
    completed = run("dynamic-completed", checkpoint)
    assert_identical_tensors(baseline, resumed)
    assert_identical_tensors(baseline, completed)


def test_dynamic_weight_only_quantized_tensors_equal_after_resume(
    tmp_path, monkeypatch
):
    from gptqmodel.quantization.config import RTNConfig

    torch.manual_seed(1234)
    native = tmp_path / "native"
    config_args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    native_model = build_native_model("llama", config_args, moe_intermediate_size=32)
    native_model.save_pretrained(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)

    def run(output, checkpoint):
        torch.manual_seed(6789)
        # FP8 is load-only (#5242), so the dynamic weight-only layout resumes
        # through RTN, which still quantizes (#5271).
        config = RTNConfig(
            bits=4,
            group_size=32,
            device="cpu",
            offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / f"offload-{output}"),
            dynamic={
                r"+:^model\.layers\.0\.self_attn\.q$": {
                    "bits": 8,
                },
            },
        )
        model = GPTQModel.load(
            str(native), quant=config, backend=BACKEND.TORCH
        )
        model.quantize(
            CalibrationConfig(
                dataset=calibration,
                batch_size=1,
            ),
            backend=BACKEND.TORCH,
            checkpoint=checkpoint,
        )
        model.save(tmp_path / output)
        loaded = GPTQModel.load(
            str(tmp_path / output), device="cpu", backend=BACKEND.TORCH
        )
        q_proj = loaded.model.model.layers[0].self_attn.q
        assert q_proj.bits == 8
        del loaded
        return load_file(tmp_path / output / "model.safetensors")

    baseline = run("weight-only-baseline", None)
    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    checkpoint = CheckpointConfig(tmp_path / "weight-only-checkpoints")
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("weight-only-interrupted", checkpoint)

    resumed = run("weight-only-resumed", checkpoint)

    assert_identical_tensors(baseline, resumed)


def test_runtime_calibration_exclusions_survive_resume(tmp_path, monkeypatch):
    torch.manual_seed(1234)
    native = tmp_path / "native"
    config_args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    native_model = build_native_model(
        "qwen3_moe", config_args, moe_intermediate_size=32
    )
    # Top-k routing with tied logits leaves the final experts without
    # calibration traffic, forcing runtime exclusions in the first layer.
    with torch.no_grad():
        native_model.model.layers[0].mlp.gate.weight.zero_()
    native_model.save_pretrained(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)

    def run(output, checkpoint):
        torch.manual_seed(6789)
        config = QuantizeConfig(
            bits=4,
            group_size=32,
            desc_act=False,
            device="cpu",
            fallback=None,
            offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / f"offload-{output}"),
            moe=MoEConfig(routing=ExpertsRoutingOverride(num_experts_per_tok=2)),
        )
        model = GPTQModel.load(
            str(native), quant=config, backend=BACKEND.TORCH
        )
        model.quantize(
            CalibrationConfig(
                dataset=calibration,
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
            checkpoint=checkpoint,
        )
        model.save(tmp_path / output)
        saved_config = json.loads(
            (tmp_path / output / "quantize_config.json").read_text()
        )
        assert any(
            pattern.startswith(r"-:model\.layers\.0\.mlp\.experts\.")
            for pattern in saved_config["dynamic"]
        )
        loaded = GPTQModel.load(
            str(tmp_path / output), device="cpu", backend=BACKEND.TORCH
        )
        del loaded
        return load_file(tmp_path / output / "model.safetensors")

    baseline = run("runtime-baseline", None)
    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    checkpoint = CheckpointConfig(tmp_path / "runtime-checkpoints")
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("runtime-interrupted", checkpoint)

    resumed = run("runtime-resumed", checkpoint)

    assert_identical_tensors(baseline, resumed)


def test_checkpoint_identity_preserves_dynamic_rule_order():
    specific = r"+:^model\.layers\.0\.self_attn\.q$"
    broad = r"+:^model\.layers\.0\."
    module_name = "model.layers.0.self_attn.q"

    first = QuantizeConfig(
        bits=4,
        group_size=32,
        dynamic={specific: {"bits": 3}, broad: {"bits": 8}},
    )
    second = QuantizeConfig(
        bits=4,
        group_size=32,
        dynamic={broad: {"bits": 8}, specific: {"bits": 3}},
    )

    assert first.resolve_module_config(module_name).get("bits") == 3
    assert second.resolve_module_config(module_name).get("bits") == 8
    assert _checkpoint_quantization_identity(first) != _checkpoint_quantization_identity(second)


def test_checkpoint_identity_ignores_runtime_calibration_exclusions():
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        dynamic={r"+:^model\.layers\.0\.": {"bits": 8}},
    )
    before = _checkpoint_quantization_identity(config)
    pattern = r"-:^model\.layers\.0\.mlp\.experts\.7\.down_proj$"
    config.dynamic[pattern] = {}
    config._runtime_dynamic_exclusions = {pattern}

    assert _checkpoint_quantization_identity(config) == before


def test_checkpoint_identity_keeps_empty_dynamic_equivalent_to_none():
    config = QuantizeConfig(bits=4, group_size=32)
    before = _checkpoint_quantization_identity(config)
    pattern = r"-:^model\.layers\.0\.mlp\.experts\.7\.down_proj$"
    config.dynamic = {pattern: {}}
    config._runtime_dynamic_exclusions = {pattern}

    assert _checkpoint_quantization_identity(config) == before


def test_checkpoint_capture_accepts_dynamic_awq_kernel(tmp_path):
    from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import FORMAT, AWQConfig

    config = AWQConfig(bits=8, group_size=32, format=FORMAT.GEMM)
    model = torch.nn.Module()
    model.proj = AwqTorchLinear(
        bits=8,
        group_size=32,
        desc_act=False,
        sym=True,
        in_features=32,
        out_features=32,
        format=FORMAT.GEMM,
        register_buffers=True,
    )
    adapter = GPTQCheckpointAdapter()
    adapter.model = SimpleNamespace(
        model=model,
        quantize_config=config,
        qlinear_kernel=AwqGEMMLinear,
    )
    adapter.offload = tmp_path
    adapter._artifacts = {}
    adapter.processors = [
        SimpleNamespace(
            continuation_state_dict=lambda: {},
            lock=threading.Lock(),
        )
    ]
    adapter.processor = adapter.processors[0]
    adapter.shared_state = {}
    adapter.execution = SimpleNamespace(execution_state_dict=lambda: {})
    adapter._quantization_identity = _checkpoint_quantization_identity(config)

    state, artifacts = adapter.capture()

    assert set(artifacts) == {"proj"}
    assert state["modules"]["proj"]["kernel"].endswith(".AwqTorchLinear")


def test_checkpoint_roundtrip_restores_runtime_dynamic_exclusions(tmp_path):
    class _Execution:
        def __init__(self):
            self.state = {"logical_index": 0}

        def execution_state_dict(self):
            return dict(self.state)

        def load_execution_state_dict(self, state):
            self.state = dict(state)

    class _Processor:
        def __init__(self):
            self.lock = threading.Lock()
            self.loaded = None

        def continuation_state_dict(self):
            return {"cursor": 1}

        def load_continuation_state_dict(self, state):
            self.loaded = state

    def adapter(config):
        checkpoint = GPTQCheckpointAdapter()
        checkpoint.model = SimpleNamespace(
            model=torch.nn.Module(),
            quantize_config=config,
            qlinear_kernel=torch.nn.Linear,
        )
        checkpoint.offload = tmp_path
        checkpoint._artifacts = {}
        checkpoint.processors = [_Processor()]
        checkpoint.processor = checkpoint.processors[0]
        checkpoint.shared_state = {"progress": 1}
        checkpoint.execution = _Execution()
        checkpoint._quantization_identity = _checkpoint_quantization_identity(config)
        return checkpoint

    broad_rule = r"+:^model\.layers\.0\."
    runtime_rule = r"-:^model\.layers\.0\.mlp\.experts\.7\.down_proj$"
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        dynamic={broad_rule: {"bits": 8}, runtime_rule: {}},
    )
    config._runtime_dynamic_exclusions = {runtime_rule}
    source = adapter(config)

    state, artifacts = source.capture()

    resumed_config = QuantizeConfig(
        bits=4,
        group_size=32,
        dynamic={broad_rule: {"bits": 8}},
    )
    resumed = adapter(resumed_config)
    resumed.restore(state, artifacts)

    assert state["runtime_dynamic_exclusions"] == {runtime_rule: {}}
    assert type(state["runtime_dynamic_exclusions"][runtime_rule]) is dict
    assert resumed_config.dynamic == config.dynamic
    assert resumed_config._runtime_dynamic_exclusions == {runtime_rule}
    assert resumed.processors[0].loaded == {"cursor": 1}


def test_resumed_quantize_leaves_a_usable_in_session_model(tmp_path, monkeypatch):
    """#4572 + #4562: a resumed run must honour the #4498 in-session contract.

    The checkpoint-restored packed layers were meta with no offload hook, so the
    loop-exit restore skipped them, and the excluded dense layer kept the
    `param.data =` parameters that cannot take part in a forward.
    """

    torch.manual_seed(1234)
    native = tmp_path / "native"
    config_args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    build_native_model("llama", config_args, moe_intermediate_size=32).save_pretrained(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)

    def run(output, checkpoint):
        torch.manual_seed(6789)
        config = QuantizeConfig(
            bits=4,
            group_size=32,
            desc_act=False,
            device="cpu",
            offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / f"offload-{output}"),
            dynamic={r"-:^model\.layers\.1\.": {}},
        )
        model = GPTQModel.load(str(native), quant=config, backend=BACKEND.TORCH)
        model.quantize(
            CalibrationConfig(
                dataset=calibration,
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
            checkpoint=checkpoint,
        )
        return model

    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    checkpoint = CheckpointConfig(tmp_path / "checkpoints")
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("interrupted", checkpoint)

    resumed = run("resumed", checkpoint)

    meta = [
        name
        for name, tensor in list(resumed.model.named_parameters())
        + list(resumed.model.named_buffers())
        if tensor.is_meta
    ]
    assert meta == []
    for name, parameter in resumed.model.named_parameters():
        parameter._version  # raises for the #4572 leftovers
    ids = tokenizer("the quick brown fox", return_tensors="pt")["input_ids"]
    with torch.inference_mode():
        assert resumed.model(input_ids=ids).logits.shape[:2] == (1, ids.shape[1])


def _tiny_native(tmp_path, family):
    torch.manual_seed(1234)
    native = tmp_path / "native"
    config_args = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    build_native_model(family, config_args, moe_intermediate_size=32).save_pretrained(native)
    return native, _build_calibration_dataset(_build_local_tokenizer(native))


def _quantize_tiny(
    tmp_path,
    native,
    calibration,
    family,
    output,
    checkpoint,
    rtn=False,
    device="cpu",
    spill_path=None,
    lm_head=False,
):
    from gptqmodel.quantization.config import RTNConfig

    torch.manual_seed(6789)
    config = (RTNConfig if rtn else QuantizeConfig)(
        bits=4,
        group_size=32,
        **({} if rtn else {"desc_act": False}),
        device=device,
        lm_head=lm_head,
        offload_to_disk=True,
        offload_to_disk_path=str(tmp_path / f"offload-{output}"),
        moe=MoEConfig(routing=ExpertsRoutingOverride())
        if family == "qwen3_moe"
        else None,
    )
    model = GPTQModel.load(str(native), quant=config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1, spill_path=spill_path),
        backend=BACKEND.TORCH,
        checkpoint=checkpoint,
    )
    model.save(tmp_path / output)
    return load_file(tmp_path / output / "model.safetensors")


@pytest.mark.parametrize(
    ("family", "rtn", "device", "stop_group"),
    [
        pytest.param(family, rtn, "cpu", 1, id=f"{family}-{'rtn' if rtn else 'gptq'}")
        for family in ("llama", "qwen3_moe")
        for rtn in (False, True)
    ]
    # Every subset of layer 1 committed, its layer step not.
    + [pytest.param("llama", False, "cpu", 3, id="llama-gptq-last-subset")]
    + [
        pytest.param(
            family,
            False,
            "cuda:0",
            1,
            id=f"{family}-gptq-cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda:0"),
        )
        for family in ("llama", "qwen3_moe")
    ],
)
def test_quantized_tensors_equal_after_subset_resume(
    tmp_path, monkeypatch, family, rtn, device, stop_group
):
    from gptqmodel.looper.extension import LoopStep
    from gptqmodel.looper.gptq_processor import GPTQProcessor
    from gptqmodel.looper.weight_only_looper import WeightOnlyLooper

    native, calibration = _tiny_native(tmp_path, family)
    baseline = _quantize_tiny(tmp_path, native, calibration, family, "baseline", None, rtn, device)
    checkpoint = CheckpointConfig(tmp_path / "checkpoints", interval="subset:1")
    boundaries = []
    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        boundaries.append(boundary.step)
        if boundary.step == LoopStep("subset", 1, f"model.layers.1:subset{stop_group}"):
            assert rtn or boundary.pending, "GPTQ subsets stay unfinalized until the layer ends"
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            _quantize_tiny(tmp_path, native, calibration, family, "interrupted", checkpoint, rtn, device)
    assert [step.kind for step in boundaries[:3]] == ["subset"] * 3

    processed = []
    if rtn:
        quantize = WeightOnlyLooper._quantize_subset_modules

        def record(looper, modules):
            processed.extend(module.full_name for module in modules)
            return quantize(looper, modules)

        monkeypatch.setattr(WeightOnlyLooper, "_quantize_subset_modules", record)
    else:
        process = GPTQProcessor.process

        def record(processor, module, *args, **kwargs):
            processed.append(module.full_name)
            return process(processor, module, *args, **kwargs)

        monkeypatch.setattr(GPTQProcessor, "process", record)
    resumed = _quantize_tiny(tmp_path, native, calibration, family, "resumed", checkpoint, rtn, device)
    # Layer-1 subsets up to stop_group (q/k/v, o_proj, then the MLP groups)
    # were committed and are never quantized again; the rest of layer 1 is.
    if stop_group == 1:
        assert processed and all(".layers.1.mlp." in name for name in processed)
    else:
        assert not processed
    assert_identical_tensors(baseline, resumed)


def test_module_results_skip_solved_experts_after_kill(tmp_path):
    """SIGKILL after 3 of the 8 layer-1 expert gate/up solves; resume solves 5."""
    native, _ = _tiny_native(tmp_path, "qwen3_moe")
    driver = Path(__file__).with_name("checkpoint_quantization_driver.py")

    def run(mode, expected):
        output = tmp_path / mode
        result = run_guarded_driver(
            [
                sys.executable,
                str(driver),
                "--model",
                str(native),
                "--checkpoint",
                str(tmp_path / "checkpoints"),
                "--output",
                str(output),
                "--mode",
                mode,
                "--interval",
                "subset:1",
                "--module-results",
                "--trace-process",
            ],
            tmp_path=tmp_path,
            mode=mode,
            timeout=300,
        )
        assert result.returncode == expected, (
            result.stdout.decode()[-10000:] + result.stderr.decode()[-10000:]
        )
        return result.stdout.decode(), output

    def processed(stdout):
        return [line.split(" ", 1)[1] for line in stdout.splitlines() if line.startswith("PROCESS ")]

    reference, baseline_path = run("baseline", 0)
    killed, _ = run("kill-results", -signal.SIGKILL)
    saved = [line.split(" ", 1)[1] for line in killed.splitlines() if line.startswith("RESULT_SAVED ")]
    assert len(saved) == 3
    expert_gate_up = {
        name
        for name in processed(reference)
        if ".layers.1.mlp.experts." in name and name.endswith(("gate", "up"))
    }
    assert len(expert_gate_up) == 8 and set(saved) <= expert_gate_up
    resumed, resumed_path = run("run", 0)
    resumed_names = processed(resumed)
    # Layer 0 and layer-1 attention were committed; 3 expert solves are reused.
    assert not [name for name in resumed_names if ".layers.0." in name or ".self_attn." in name]
    assert sorted(name for name in resumed_names if name in expert_gate_up) == sorted(
        expert_gate_up - set(saved)
    )
    assert_identical_tensors(
        load_file(baseline_path / "model.safetensors"),
        load_file(resumed_path / "model.safetensors"),
    )


def test_module_result_misses_when_hessian_changes(tmp_path, monkeypatch):
    import shutil

    from gptqmodel.looper.gptq_processor import GPTQProcessor
    from gptqmodel.quantization.gptq import GPTQ

    native, calibration = _tiny_native(tmp_path, "qwen3_moe")
    config = CheckpointConfig(tmp_path / "checkpoints", interval="subset:1", module_results=True)

    class Crash(Exception):
        pass

    saved = []
    save_result = CheckpointExtension.save_result

    def crash_after_three(extension, key, state):
        # The run "dies" after its third layer-1 expert result: the solves
        # still draining afterwards never reach the store.
        if len(saved) == 3:
            return
        save_result(extension, key, state)
        if state["stat"]["layer"] == 1 and ".experts." in state["stat"]["module"]:
            saved.append(state["stat"]["module"])
            if len(saved) == 3:
                raise Crash

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "save_result", crash_after_three)
        with pytest.raises(Crash):
            _quantize_tiny(tmp_path, native, calibration, "qwen3_moe", "interrupted", config)
    shutil.copytree(tmp_path / "checkpoints", tmp_path / "tampered")

    processed = []
    process = GPTQProcessor.process

    def record(processor, module, *args, **kwargs):
        if ".layers.1.mlp.experts." in module.full_name and module.name.endswith(("gate", "up")):
            processed.append(module.full_name)
        return process(processor, module, *args, **kwargs)

    monkeypatch.setattr(GPTQProcessor, "process", record)
    _quantize_tiny(tmp_path, native, calibration, "qwen3_moe", "control", config)
    assert len(processed) == 5

    # Another calibration batch scale reaches only the layer-1 expert Hessians.
    add_batch = GPTQ.add_batch

    def scaled(task, inp, out, batch_index=None):
        if ".layers.1.mlp.experts." in task._named_module.full_name:
            inp = inp * 1.5
        return add_batch(task, inp, out, batch_index=batch_index)

    monkeypatch.setattr(GPTQ, "add_batch", scaled)
    processed.clear()
    _quantize_tiny(
        tmp_path,
        native,
        calibration,
        "qwen3_moe",
        "tampered",
        replace(config, path=tmp_path / "tampered"),
    )
    assert len(processed) == 8


@pytest.mark.parametrize("interval", ["layer:1", "subset:1"])
def test_checkpoint_plan_steps(tmp_path, monkeypatch, interval):
    from gptqmodel.looper.extension import LoopStep

    native, calibration = _tiny_native(tmp_path, "llama")
    plans = []
    prepare = CheckpointExtension.prepare

    def record(extension, plan, identity):
        plans.append(plan.steps)
        return prepare(extension, plan, identity)

    monkeypatch.setattr(CheckpointExtension, "prepare", record)
    _quantize_tiny(
        tmp_path, native, calibration, "llama", "plan", CheckpointConfig(tmp_path / "ckpt", interval=interval)
    )
    expected = []
    for index in range(2):
        name = f"model.layers.{index}"
        if interval == "subset:1":
            # q/k/v, o, gate/up and down run as four subsets.
            expected += [LoopStep("subset", index, f"{name}:subset{group}") for group in range(4)]
        expected.append(LoopStep("layer", index, name))
    assert plans == [tuple(expected)]


@pytest.mark.parametrize(
    ("family", "device", "lm_head"),
    [pytest.param(family, "cpu", False, id=f"{family}-cpu") for family in ("llama", "qwen3_moe")]
    + [pytest.param("llama", "cpu", True, id="llama-cpu-lm_head")]
    + [
        pytest.param(
            family,
            "cuda:0",
            False,
            id=f"{family}-cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda:0"),
        )
        for family in ("llama", "qwen3_moe")
    ],
)
def test_spilled_layer_inputs_are_bit_identical_and_resume(tmp_path, monkeypatch, family, device, lm_head):
    """``CalibrationConfig.spill_path`` moves layer inputs to disk, never the result."""
    import gc

    from gptqmodel.looper import input_cache
    from gptqmodel.looper.extension import LoopStep

    native, calibration = _tiny_native(tmp_path, family)
    quantize = functools.partial(_quantize_tiny, tmp_path, native, calibration, family, device=device, lm_head=lm_head)
    baseline = quantize("baseline", None)

    spill = tmp_path / "spill"
    spilled_passes = []
    finalize = input_cache.DiskBackedLayerOutputWriter.finalize

    def record(writer):
        sequence = finalize(writer)
        spilled_passes.append(
            (writer.layer_index, {sequence.batch_placement(index)[1] for index in range(len(sequence))})
        )
        return sequence

    monkeypatch.setattr(input_cache.DiskBackedLayerOutputWriter, "finalize", record)
    spilled = quantize("spilled", None, spill_path=spill)
    # The capture (stored on CPU) and layer 0's replay (stored on the layer
    # device), which is everything layer 1 reads, went to disk; with lm_head
    # so did layer 1's replay, which the head reads through its norm hook.
    assert spilled_passes == [
        (0, {torch.device("cpu")}),
        (0, {torch.device(device)}),
    ] + ([(1, {torch.device(device)})] if lm_head else [])
    assert_identical_tensors(baseline, spilled)
    gc.collect()
    assert list(spill.iterdir()) == []

    if lm_head:
        return  # checkpoints reject lm_head quantization

    # Spill composes with subset resume: stop after layer 1's first subset.
    checkpoint = CheckpointConfig(tmp_path / "checkpoints", interval="subset:1")
    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step == LoopStep("subset", 1, "model.layers.1:subset1"):
            signal.raise_signal(signal.SIGTERM)
        original(extension, boundary)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            quantize("interrupted", checkpoint, spill_path=spill)
    resumed = quantize("resumed", checkpoint, spill_path=spill)
    assert_identical_tensors(baseline, resumed)


def test_checkpoint_preserves_calibration_shuffle_across_ambient_rng_states(tmp_path, monkeypatch):
    import random

    native, samples = _tiny_native(tmp_path, "llama")
    calibration = CalibrationConfig(dataset=samples, sort="shuffle", min_length=1, batch_size=1)
    resume = CheckpointConfig(tmp_path / "shuffle-checkpoint")

    def quantize(name, seed, checkpoint):
        random.seed(seed)
        model = GPTQModel.load(str(native), quant=QuantizeConfig(
            bits=4, group_size=32, desc_act=False, device="cpu", offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / f"offload-{name}"),
        ), backend=BACKEND.TORCH)
        model.quantize(calibration, backend=BACKEND.TORCH, checkpoint=checkpoint)
        model.save(tmp_path / name)
        return load_file(tmp_path / name / "model.safetensors")

    original = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            extension.request_stop()
        return original(extension, boundary)

    rng_state = random.getstate()
    try:
        expected = quantize("uninterrupted", 123, CheckpointConfig(tmp_path / "fresh-checkpoint"))
        with monkeypatch.context() as patch:
            patch.setattr(CheckpointExtension, "on_boundary", stop)
            with pytest.raises(CheckpointStopped):
                quantize("interrupted", 123, resume)
        actual = quantize("resumed", 999, resume)
    finally:
        random.setstate(rng_state)

    assert_identical_tensors(expected, actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA auto batch sizing")
def test_checkpoint_reuses_resolved_auto_batch_size_when_cuda_memory_changes(tmp_path, monkeypatch):
    from gptqmodel.models.base import BaseQModel

    native, samples = _tiny_native(tmp_path, "llama")
    checkpoint = CheckpointConfig(tmp_path / "auto-checkpoints")
    calibration = CalibrationConfig(dataset=samples, batch_size="auto", min_length=1)
    original_estimator = BaseQModel._auto_calibration_batch_size
    estimator_inputs = []

    def quantize(label, free, state):
        def estimate(model, config):
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda, "mem_get_info", lambda index: (free, 24 * 2**30))
                estimator_inputs.append(free)
                return original_estimator(model, config)

        with monkeypatch.context() as patch:
            patch.setattr(BaseQModel, "_auto_calibration_batch_size", estimate)
            qcfg = QuantizeConfig(
                bits=4, group_size=32, desc_act=False, device="cuda:0", offload_to_disk=True,
                offload_to_disk_path=str(tmp_path / f"offload-{label}"),
            )
            model = GPTQModel.load(str(native), quant=qcfg, backend=BACKEND.TORCH)
            model.quantize(calibration, backend=BACKEND.TORCH, checkpoint=state)
            model.save(tmp_path / label)
        return load_file(tmp_path / label / "model.safetensors")

    original_boundary = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            extension.request_stop()
        return original_boundary(extension, boundary)

    expected = quantize("full-auto", 16384, CheckpointConfig(tmp_path / "full-auto-checkpoints"))
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            quantize("interrupted-auto", 16384, checkpoint)
    actual = quantize("resumed-auto", 2**30, checkpoint)

    assert estimator_inputs == [16384, 16384]
    assert_identical_tensors(expected, actual)
