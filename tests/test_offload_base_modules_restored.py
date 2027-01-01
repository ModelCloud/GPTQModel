# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for #4203.

Quantization offloads the embedding/lm_head base modules to disk. The in-session
model must stay usable before and after ``quantize()`` returns: with the old
meta offload, ``tie_weights()`` re-pointed ``lm_head.weight`` at the meta
embedding parameter. File-backed offload keeps real (mapped) tensors and rebinds
every alias, so the tie must survive the offload itself.
"""

import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.utils.offload import (
    capture_offloaded_base_modules,
    is_meta_module,
    offload_to_disk,
    restore_offloaded_modules,
)
from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module
from gptqmodel.weight_loader.filebacked import is_file_backed


BASE_MODULES = ("model.embed_tokens", "model.rotary_emb", "lm_head")
DISPATCH_MODULES = ("model.norm", "model.rotary_emb", "lm_head")


def _tiny_tied_model(*, tie_word_embeddings: bool = True) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        # Embedding payload must exceed the 4 KiB small-module offload cutoff.
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=tie_word_embeddings,
    )
    return LlamaForCausalLM(config).eval()


def _offload_tied_base_modules(model, tmp_path):
    entries = capture_offloaded_base_modules(model, BASE_MODULES)
    offload_to_disk(model=model, module=list(BASE_MODULES), disk_path=str(tmp_path))
    # Trigger: the embedding really went through the offload, and the tied head
    # was rebound with it (one tensor, not two copies).
    assert is_file_backed(model.get_input_embeddings())
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    # Mirrors ``CheckpointSource.materialize_submodule``: every layer materialization
    # re-ties the output head to the input embedding parameter.
    model.tie_weights()
    assert not is_meta_module(model.get_input_embeddings())
    assert model.device.type == "cpu"
    return entries


def _assert_runnable(model, *, tied: bool = True):
    embed = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    assert not embed.is_meta
    assert not head.is_meta
    if tied:
        assert head is embed
    assert model.device.type == "cpu"
    ids = torch.tensor([[1, 3, 5]])
    with torch.inference_mode():
        logits = model(input_ids=ids).logits
    assert torch.isfinite(logits).all()
    assert logits.shape == (1, 3, 32)


def _bare_looper(model, entries):
    """A ``ModuleLooper`` built without ``__init__`` but with the loop's state.

    ``loop()`` reads ``_inflight_layer`` on the failure path (#4546) and drains
    ``_dangling_threads`` before restoring anything (#4595); a double without
    them raises ``AttributeError`` while handling the injected failure. The
    success path also reads the clean-stop event (#9513), which ``__init__``
    installs but ``object.__new__`` does not.
    """
    looper = object.__new__(ModuleLooper)
    looper.gptq_model = SimpleNamespace(model=model)
    looper._offloaded_base_modules = entries
    looper._inflight_layer = None
    looper._loop_stop_event = threading.Event()
    looper._loop_stop_exc = None
    looper._dangling_threads_lock = threading.Lock()
    looper._dangling_threads = []
    return looper


def test_restore_offloaded_modules_materializes_tied_embeddings(tmp_path):
    model = _tiny_tied_model()
    entries = _offload_tied_base_modules(model, tmp_path)

    assert restore_offloaded_modules(model, entries, strict=True) == []

    _assert_runnable(model)


def test_restore_offloaded_modules_accepts_already_materialized_modules(tmp_path):
    """Non-offloaded base modules (rotary embeddings, norm) must not fail restore."""
    model = _tiny_tied_model()
    entries = _offload_tied_base_modules(model, tmp_path)
    assert not is_meta_module(model.model.rotary_emb)

    restore_offloaded_modules(model, entries, strict=True)

    assert not is_meta_module(model.model.rotary_emb)


def _attach_loader_dispatch_hooks(model):
    """Attach the resident hooks a device map puts on dispatched modules.

    CPU-only stand-in for the loader's hooks: the hook type, its ownership of
    the module's forward and the removal path are identical, and the bug
    (removing a hook this function did not install) is device-agnostic.
    """

    hooks = {}
    for name in DISPATCH_MODULES:
        hook = AlignDevicesHook(
            torch.device("cpu"),
            io_same_device=True,
            place_submodules=False,
        )
        add_hook_to_module(model.get_submodule(name), hook, append=True)
        hooks[name] = hook
    return hooks


def test_restore_offloaded_modules_preserves_loader_dispatch_hooks(tmp_path):
    """#6156: undo_offload_to_disk must remove only its own offload hooks.

    A dispatched load installs a resident ``AlignDevicesHook`` on
    ``model.norm``/``rotary_emb``/``lm_head`` that moves their inputs to the
    module's execution device. ``offload_to_disk`` appends its temporary
    offload hook to the same modules; restoring the base modules removed the
    whole hook and left the in-session forward mixing devices.
    """

    model = _tiny_tied_model(tie_word_embeddings=False)
    hooks = _attach_loader_dispatch_hooks(model)
    modules = (*BASE_MODULES, "model.norm")
    entries = capture_offloaded_base_modules(model, modules)
    offload_to_disk(model=model, module=list(modules), disk_path=str(tmp_path))

    # lm_head is large enough to be offloaded; norm is below the 4 KiB cutoff
    # and rotary_emb owns no tensors, so those two are skipped by offload but
    # still passed to the restore.
    assert is_file_backed(model.lm_head) and not is_meta_module(model.lm_head)
    assert not is_file_backed(model.model.norm)
    assert not is_file_backed(model.model.rotary_emb)

    assert restore_offloaded_modules(model, entries, strict=True) == []

    for name, hook in hooks.items():
        module = model.get_submodule(name)
        # Identity proves the loader hook survived and no offload hook was
        # appended (it would be a SequentialHook).
        assert module.__dict__.get("_placement_hook") is hook
    _assert_runnable(model, tied=False)


def test_loop_restores_base_modules_on_success(monkeypatch, tmp_path):
    model = _tiny_tied_model()
    entries = _offload_tied_base_modules(model, tmp_path)

    looper = _bare_looper(model, entries)
    monkeypatch.setattr(looper, "_loop_impl", lambda **_kwargs: "finished")

    assert looper.loop() == "finished"
    _assert_runnable(model)
    assert looper._offloaded_base_modules == []


def test_loop_restores_base_modules_when_quantize_fails(monkeypatch, tmp_path):
    model = _tiny_tied_model()
    entries = _offload_tied_base_modules(model, tmp_path)

    looper = _bare_looper(model, entries)

    def _boom(**_kwargs):
        raise RuntimeError("quantize failed")

    monkeypatch.setattr(looper, "_loop_impl", _boom)

    with pytest.raises(RuntimeError, match="quantize failed"):
        looper.loop()

    # The original failure is preserved, but the model is not left on meta.
    assert not is_meta_module(model.get_input_embeddings())
    assert model.device.type == "cpu"


def test_capture_skips_a_base_module_that_offload_would_skip():
    """#6184: a real parameter must not hide a ``meta`` non-persistent buffer.

    ``offload_to_disk`` skips any module that owns a ``meta`` tensor, so the
    capture list must skip it too. Recording it made the strict restore report
    ``model.audio_tower`` as a leftover even though this run never offloaded it.
    """

    class _Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(8))
            self.register_buffer("scratch", torch.empty(2, device="meta"), persistent=False)

    class _Tree(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_tower = _Tower()

    tree = _Tree()
    assert not tree.audio_tower.weight.is_meta
    assert tree.audio_tower.scratch.is_meta

    assert capture_offloaded_base_modules(tree, ["audio_tower"]) == []


def test_strict_restore_still_rejects_a_real_meta_leftover():
    """The capture fix must not weaken the end-of-run check for real leftovers."""

    model = _tiny_tied_model()
    embed_tokens = model.model.embed_tokens
    embed_tokens.to_empty(device=torch.device("meta"))
    assert is_meta_module(embed_tokens)

    with pytest.raises(RuntimeError, match="base modules remain on the meta device"):
        restore_offloaded_modules(
            model,
            [("model.embed_tokens", embed_tokens, torch.device("cpu"))],
            strict=True,
        )
