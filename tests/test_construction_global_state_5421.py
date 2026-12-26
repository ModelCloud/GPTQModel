# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native construction scopes protect process state during concurrent loads."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch

from gptqmodel.models.loader import (
    _default_dtype_outside_construction,
)
from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from gptqmodel.models.ports.runtime.checkpoint_io import _construction_context
from gptqmodel.utils.hf import assert_loaded_model_state
from tests.tiny_tokenizer import write_tiny_tokenizer


def _tiny_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )


def _is_tied(model) -> bool:
    return model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()


def _wait_alive(thread: threading.Thread, seconds: float) -> bool:
    """Whether ``thread`` is still running after ``seconds`` (bounded wait)."""

    thread.join(timeout=seconds)
    return thread.is_alive()


class _ParallelWindow:
    """Hold a native construction context open on another thread."""

    def __init__(self, factory):
        self._factory = factory
        self.holding = threading.Event()
        self.release = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        with self._factory():
            self.holding.set()
            self.release.wait(30)

    def __enter__(self):
        self.thread.start()
        assert self.holding.wait(30), "the parallel construction window never opened"
        return self

    def __exit__(self, *_exc):
        self.release.set()
        self.thread.join(30)
        return False


def test_default_dtype_capture_waits_out_a_parallel_window():
    """The dtype captured for the load invariant is the settled process value."""

    captured = {}

    def capture():
        captured["dtype"] = _default_dtype_outside_construction()

    with _ParallelWindow(
        lambda: _construction_context(torch.bfloat16, model_class_name="Tiny")
    ):
        thread = threading.Thread(target=capture, daemon=True)
        thread.start()
        assert _wait_alive(thread, 0.5), (
            "the load captured another thread's temporary default dtype (#5421)"
        )

    thread.join(30)
    assert captured["dtype"] is torch.float32


def test_load_state_check_waits_out_a_parallel_window():
    """A correct load is not rejected because another thread changed the dtype."""

    model = Qwen2ForCausalLM(_tiny_config())
    errors = []

    def check():
        try:
            assert_loaded_model_state(
                model, api_name="test.load", default_dtype_before=torch.float32
            )
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    with _ParallelWindow(
        lambda: _construction_context(torch.bfloat16, model_class_name="Tiny")
    ):
        thread = threading.Thread(target=check, daemon=True)
        thread.start()
        assert _wait_alive(thread, 0.5), (
            "the load-state check observed another thread's dtype window and "
            "reported a change the load did not make (#5421)"
        )

    thread.join(30)
    assert not errors, f"the check rejected a correct load: {errors!r}"


def test_norm_teacher_load_takes_the_model_load_lock(monkeypatch):
    """The ``requantize(norm=...)`` teacher is a GPT-QModel-owned construction."""

    from gptqmodel.models import base as base_module
    from gptqmodel.quantization.config import NormConfig

    class _TrackingLock:
        def __init__(self):
            self.depth = 0

        def __enter__(self):
            self.depth += 1
            return self

        def __exit__(self, *_exc):
            self.depth -= 1
            return False

    lock = _TrackingLock()
    seen = {}

    class _RecordingAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            seen["path"] = path
            seen["lock_depth"] = lock.depth
            return torch.nn.Linear(4, 4)

    monkeypatch.setattr(base_module, "model_load_lock", lambda: lock)
    monkeypatch.setattr(base_module, "AutoModelForCausalLM", _RecordingAutoModel)
    # ``_requantize_norm`` resolves the teacher config before the model load;
    # a synthetic id must not reach the Hub there either.
    monkeypatch.setattr(base_module, "load_model_config", lambda *_a, **_k: _tiny_config())
    # Transformers 5.23 routes every model through a ``LocalModelLoader``, so
    # the Qwen2 teacher resolves through the port loader, not the auto class.
    # Pin the loader factory the production path actually calls.
    monkeypatch.setattr(
        base_module, "local_model_loader_for_config", lambda _config: _RecordingAutoModel
    )
    monkeypatch.setattr(
        "gptqmodel.quantization.norm_tuning.tune_norm_params",
        lambda *_args, **_kwargs: {"modules": []},
    )

    class _Owner:
        trust_remote_code = False
        load_quantized_model = True
        _module_replacement_prefixes = set()

        def __init__(self):
            self.model = Qwen2ForCausalLM(_tiny_config())

        def get_input_embeddings(self):
            return self.model.get_input_embeddings()

        def _tokenize_auto_calibration_text(self, calibration):
            return calibration

        def prepare_dataset(self, **_kwargs):
            return []

        def _calibration_batch_size(self, _calibration):
            return 1

    owner = _Owner()
    base_module.BaseQModel._requantize_norm(
        owner,
        calibration=SimpleNamespace(
            dataset=[],
            concat_size=None,
            sort=None,
            min_length=None,
            concat_separator=None,
        ),
        norm=NormConfig(teacher="fake-teacher", steps=1),
        tokenizer=None,
        names=["model.norm"],
    )

    assert seen["path"] == "fake-teacher"
    assert seen["lock_depth"] == 1, (
        "the norm-teacher from_pretrained ran outside the model-load lock (#5421)"
    )
    assert lock.depth == 0


def test_concurrent_native_construction_does_not_break_quantized_loads(tmp_path):
    """The reported scenario: loads of a tied checkpoint next to a plain load."""

    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel.quantization import RTNConfig

    torch.manual_seed(0)
    source = tmp_path / "dense"
    config = _tiny_config()
    Qwen2ForCausalLM(config).to(torch.float16).save_pretrained(source)
    # #6386 rejects a checkpoint with no tokenizer files.
    write_tiny_tokenizer(source, vocab_size=config.vocab_size)

    quantized = tmp_path / "quantized"
    model = GPTQModel.load(
        str(source),
        RTNConfig(bits=4, group_size=32),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.float16,
    )
    model.quantize()
    model.save(str(quantized))
    del model

    stop = threading.Event()
    parallel_errors = []
    parallel_loads = [0]

    def parallel_construction():
        while not stop.is_set():
            try:
                loaded = Qwen2ForCausalLM.from_pretrained(
                    source, dtype=torch.bfloat16
                )
                del loaded
                parallel_loads[0] += 1
            except BaseException as exc:  # noqa: BLE001 - reported below
                parallel_errors.append(exc)

    thread = threading.Thread(target=parallel_construction, daemon=True)
    thread.start()
    failures = []
    try:
        for _ in range(5):
            try:
                loaded = GPTQModel.load(
                    str(quantized),
                    backend=BACKEND.TORCH,
                    device="cpu",
                    dtype=torch.float16,
                )
            except BaseException as exc:  # noqa: BLE001 - reported below
                failures.append(exc)
                continue
            assert _is_tied(loaded.model), "the loaded shell lost its tied lm_head"
            del loaded
    finally:
        stop.set()
        thread.join(60)

    assert parallel_loads[0] > 0, "the parallel construction never ran"
    assert not parallel_errors, f"the parallel construction failed: {parallel_errors!r}"
    assert not failures, f"{len(failures)} load(s) failed: {failures!r}"
