# SPDX-License-Identifier: Apache-2.0
import ctypes
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.looper import checkpoint as checkpoint_module
from gptqmodel.looper import gptq_checkpoint
from gptqmodel.looper.checkpoint_store import (
    CheckpointConfig,
    CheckpointError,
    CheckpointStore,
)
from gptqmodel.looper.continuation import ContinuationCodec
from gptqmodel.looper.gptq_checkpoint import QuantizationCheckpointAdapter
from gptqmodel.quantization.config import GPTQConfig


def adapter_for(model, tmp_path):
    adapter = QuantizationCheckpointAdapter()
    adapter.model = SimpleNamespace(model=model, quantize_config=None)
    adapter.execution = SimpleNamespace(
        execution_state_dict=dict, load_execution_state_dict=lambda state: None
    )
    adapter.processors = ()
    adapter.processor = SimpleNamespace(lock=threading.Lock())
    adapter.shared_state = {"placement": torch.device("cpu")}
    adapter.offload = tmp_path
    adapter._artifacts = {}
    return adapter


def test_auto_checkpoint_path_uses_offload_root(tmp_path):
    offload_root = tmp_path / "offload"
    offload_root.mkdir()
    captured = {}

    class DummyExtension:
        def __init__(self, config, adapter):
            captured["path"] = config.path
            self.store = SimpleNamespace(root=Path(config.path))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    model = SimpleNamespace(
        quantize_config=SimpleNamespace(
            offload_to_disk=True,
            offload_to_disk_path=str(offload_root),
        )
    )
    with (
        patch.object(checkpoint_module, "CheckpointExtension", DummyExtension),
        gptq_checkpoint.checkpoint_session(CheckpointConfig(), model),
    ):
        attempt = Path(model._checkpoint_offload_attempt_root)
    assert captured["path"] == str(offload_root)
    assert attempt.parent == offload_root
    # The attempt is run-owned state; the caller's config keeps its root so a
    # second model sharing it still resolves `auto` there (#5361).
    assert model.quantize_config.offload_to_disk_path == str(offload_root)
    assert not hasattr(model, "_checkpoint_offload_attempt_root")


def test_auto_checkpoint_path_reuses_root_after_retry(tmp_path):
    offload_root = tmp_path / "offload"
    offload_root.mkdir()
    captured = []

    class DummyExtension:
        def __init__(self, config, adapter):
            captured.append(config.path)
            self.store = SimpleNamespace(root=Path(config.path))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    model = SimpleNamespace(
        quantize_config=SimpleNamespace(
            offload_to_disk=True,
            offload_to_disk_path=str(offload_root),
        )
    )
    checkpoint = CheckpointConfig()
    with patch.object(checkpoint_module, "CheckpointExtension", DummyExtension):
        with gptq_checkpoint.checkpoint_session(checkpoint, model):
            first_attempt = Path(model._checkpoint_offload_attempt_root)
        with gptq_checkpoint.checkpoint_session(checkpoint, model):
            second_attempt = Path(model._checkpoint_offload_attempt_root)
    assert captured == [str(offload_root), str(offload_root)]
    assert first_attempt != second_attempt
    assert first_attempt.parent == second_attempt.parent == offload_root
    assert model.quantize_config.offload_to_disk_path == str(offload_root)


def test_checkpoint_session_restores_run_state_after_failure(tmp_path):
    offload_root = tmp_path / "offload"
    offload_root.mkdir()
    shared = SimpleNamespace(
        offload_to_disk=True,
        offload_to_disk_path=str(offload_root),
    )
    model = SimpleNamespace(quantize_config=shared)

    class DummyExtension:
        def __init__(self, config, adapter):
            self.store = SimpleNamespace(root=Path(config.path))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch.object(checkpoint_module, "CheckpointExtension", DummyExtension):
        with pytest.raises(RuntimeError, match="boom"):
            with gptq_checkpoint.checkpoint_session(
                CheckpointConfig(offload_root), model
            ):
                assert hasattr(model, "_checkpoint_offload_attempt_root")
                raise RuntimeError("boom")

    assert not hasattr(model, "_checkpoint_offload_attempt_root")
    assert model.quantize_config is shared
    assert shared.offload_to_disk_path == str(offload_root)


def _libc_sigaction():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.sigaction.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    libc.sigaction.restype = ctypes.c_int
    return libc


def _sigaction_handler(libc, sig):
    action = ctypes.create_string_buffer(256)
    assert libc.sigaction(int(sig), None, action) == 0
    return ctypes.c_void_p.from_buffer(action).value or 0


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal dispositions")
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_checkpoint_session_keeps_signal_handlers_after_native_clobber(
    tmp_path, sig
):
    libc = _libc_sigaction()
    previous = signal.getsignal(sig)

    def sentinel(signum, frame):
        pass

    signal.signal(sig, sentinel)
    try:
        model = SimpleNamespace(
            quantize_config=SimpleNamespace(
                offload_to_disk=True,
                offload_to_disk_path=str(tmp_path),
            )
        )

        class DummyExtension:
            def __init__(self, config, adapter):
                self.store = SimpleNamespace(root=Path(config.path))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with (
            patch.object(checkpoint_module, "CheckpointExtension", DummyExtension),
            gptq_checkpoint.checkpoint_session(
                CheckpointConfig(), model
            ),
        ):
            installed = _sigaction_handler(libc, sig)
            assert installed > 1  # neither SIG_DFL nor SIG_IGN
            assert signal.getsignal(sig).__name__ == "request_stop"
            # Native compiler/JIT code can overwrite process signal
            # dispositions directly.
            default = ctypes.create_string_buffer(256)
            assert libc.sigaction(int(sig), default, None) == 0
            assert _sigaction_handler(libc, sig) == 0
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if _sigaction_handler(libc, sig) == installed:
                    break
                time.sleep(0.005)
            else:
                pytest.fail("checkpoint signal handler was not reinstalled")

        assert signal.getsignal(sig) is sentinel
        # The guard must stop when the session ends and leave the caller's
        # handler alone rather than re-installing the session handler forever.
        assert libc.sigaction(int(sig), default, None) == 0
        time.sleep(0.05)
        assert _sigaction_handler(libc, sig) == 0
    finally:
        signal.signal(sig, previous)


def test_checkpoint_identity_includes_method_specific_settings():
    config = GPTQConfig(
        offload_to_disk=False,
        adapter=Lora(rank=4, path="adapter-source"),
    )
    baseline = gptq_checkpoint._checkpoint_quantization_identity(config)
    mutations = {
        "damp_percent": 0.06,
        "damp_auto_increment": 0.02,
        "static_groups": True,
        "adapter": Lora(rank=5, path="adapter-source"),
    }
    for name, value in mutations.items():
        original = getattr(config, name)
        setattr(config, name, value)
        try:
            assert gptq_checkpoint._checkpoint_quantization_identity(config) != baseline
        finally:
            setattr(config, name, original)


def test_checkpoint_resume_rejects_changed_method_settings(tmp_path):
    config = GPTQConfig(
        offload_to_disk=False,
        adapter=Lora(rank=4, path="adapter-source"),
    )
    baseline = {
        "quantization": gptq_checkpoint._checkpoint_quantization_identity(config)
    }
    with CheckpointStore(CheckpointConfig(tmp_path)) as store:
        store.load(baseline)
        store.commit(
            identity=baseline,
            cursor=1,
            continuation=store.put(b"state"),
            artifacts={},
        )

    config.damp_percent = 0.06
    changed = {
        "quantization": gptq_checkpoint._checkpoint_quantization_identity(config)
    }
    with (
        CheckpointStore(CheckpointConfig(tmp_path, resume="required")) as store,
        pytest.raises(CheckpointError, match="quantization"),
    ):
        store.load(changed)


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "cuda:1"])
def test_dense_scaling_state_and_aliases_roundtrip(tmp_path, device):
    if (
        device.startswith("cuda")
        and torch.cuda.device_count() <= torch.device(device).index
    ):
        pytest.skip(f"requires {device}")
    model = torch.nn.ModuleDict(
        {"a": torch.nn.Linear(4, 4), "b": torch.nn.Linear(4, 4)}
    ).to(device)
    model.b.weight = model.a.weight
    model.a.register_buffer("scale", torch.tensor([0.0, -0.0, 2.0], device=device))
    adapter = adapter_for(model, tmp_path)
    state, artifacts = adapter.capture()
    state = ContinuationCodec.loads(ContinuationCodec.dumps(state))
    expected = state["dense"]["a"]["weight"].clone()
    with torch.no_grad():
        model.a.weight.zero_()
        model.a.scale.fill_(3)
    adapter.shared_state.clear()
    adapter.restore(state, artifacts)
    assert model.a.weight is model.b.weight
    assert model.a.weight.device == torch.device(device)
    assert torch.equal(model.a.weight, expected)
    assert torch.equal(
        model.a.scale.view(torch.uint8), state["dense"]["a"]["scale"].view(torch.uint8)
    )
    assert adapter.shared_state == {"placement": torch.device("cpu")}


@pytest.mark.parametrize("owner", [None, 5, ["a"], ["a", 7], ["missing", "weight"]])
def test_bad_dense_alias_rejected_before_weight_mutation(tmp_path, owner):
    model = torch.nn.ModuleDict(
        {"a": torch.nn.Linear(4, 4), "b": torch.nn.Linear(4, 4)}
    )
    adapter = adapter_for(model, tmp_path)
    state, artifacts = adapter.capture()
    state["dense_aliases"] = {"b.weight": owner}
    original = model.a.weight
    with pytest.raises(CheckpointError, match="alias"):
        adapter.restore(state, artifacts)
    assert model.a.weight is original
