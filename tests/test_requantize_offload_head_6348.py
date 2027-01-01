# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Requantizing an offloaded head must leave a runnable offload chain (#6348).

A GPTQ checkpoint loaded with a ``max_memory`` map that spills the tail to CPU
gets a cyclic ``CpuOffload`` chain from ``simple_dispatch_model``: the first CPU
layer's ``prev_module_hook`` is the last CPU module's hook, and the last module
is the dense ``lm_head``. ``requantize(embed_quant_mode=OUTPUT)`` replaces that
head with a packed module. Before the fix the replacement got no hook, while the
first layer still chained to the detached dense head, whose weight had been
unregistered; the first in-session forward raised ``StopIteration`` inside
``CpuOffload.pre_forward``.

The CPU-only reproduction attaches the same hook cycle by hand, because a map
that mixes an accelerator with CPU is what makes the loader install the chain.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from gptqmodel import CalibrationConfig, GPTQModel, PlacementConfig, QuantizeEmbed
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.weight_loader import (
    CpuOffload,
    SequentialHook,
    UserCpuOffloadHook,
    add_hook_to_module,
)


_VOCAB = 128
_HIDDEN = 64
_INTERMEDIATE = 96
_LAYERS = 2
_PROMPT = torch.tensor([[4, 5, 6, 7]])


def _tiny_llama_dir(tie_word_embeddings: bool = False) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(0)
    path = tempfile.mkdtemp(prefix="requant_offload_6348_")
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=_VOCAB,
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            num_hidden_layers=_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            tie_word_embeddings=tie_word_embeddings,
        )
    ).save_pretrained(path)

    specials = ["<s>", "</s>", "<unk>", "<pad>"]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(specials)
    tok.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog"] * 20,
        trainer=trainers.WordLevelTrainer(special_tokens=specials, vocab_size=_VOCAB),
    )
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>").save_pretrained(path)
    return path


def _calibration_texts(count: int = 8):
    return [
        " ".join(["the quick brown fox jumps over the lazy dog"] * (1 + index % 3))
        for index in range(count)
    ]


@pytest.fixture(scope="module")
def quantized_checkpoint() -> str:
    """A small GPTQ checkpoint whose ``lm_head`` is still dense."""

    source = _tiny_llama_dir()
    output = str(Path(tempfile.mkdtemp(prefix="requant_offload_6348_q_")) / "quantized")
    model = GPTQModel.load(source, quantization=QuantizeConfig(bits=4, group_size=32), placement=PlacementConfig(device="cpu"))
    model.quantize(CalibrationConfig(dataset=_calibration_texts(), batch_size=2))
    model.save(output)
    return output


@pytest.fixture(scope="module")
def tied_quantized_checkpoint() -> str:
    """A small GPTQ checkpoint whose ``lm_head`` is tied to the embeddings.

    ``requantize(embed_quant_mode=...)`` unties the head with a fresh dense
    module before the looper installs the packed one, so the hook must follow
    that intermediate replacement as well (#6348 follow-up).
    """

    source = _tiny_llama_dir(tie_word_embeddings=True)
    output = str(Path(tempfile.mkdtemp(prefix="requant_offload_6348_tied_q_")) / "quantized")
    model = GPTQModel.load(source, quantization=QuantizeConfig(bits=4, group_size=32), placement=PlacementConfig(device="cpu"))
    model.quantize(CalibrationConfig(dataset=_calibration_texts(), batch_size=2))
    model.save(output)
    return output


def _load(checkpoint: str):
    return GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"))


def _head_name(model) -> str:
    return model.get_output_embeddings_name() or model.lm_head


def _cpu_offload_hooks(model):
    """Yield every ``CpuOffload`` hook on ``model``, including nested ones."""

    for module in model.modules():
        pending = [getattr(module, "_placement_hook", None)]
        while pending:
            hook = pending.pop()
            if hook is None:
                continue
            if isinstance(hook, SequentialHook):
                pending.extend(hook.hooks)
            elif isinstance(hook, CpuOffload):
                yield hook


def _cpu_offload_hook_of(module):
    return next(iter(_cpu_offload_hooks(module)), None)


def _attach_offload_cycle(model, names, execution_device=torch.device("cpu")) -> None:
    """Install the loader's cyclic chain over ``names`` (first -> last -> first)."""

    prev_hook = None
    for name in names:
        module = model.model.get_submodule(name)
        hook = CpuOffload(execution_device=execution_device, prev_module_hook=prev_hook)
        add_hook_to_module(module, hook)
        prev_hook = UserCpuOffloadHook(module, hook)
    if len(names) > 1:
        # ``simple_dispatch_model`` closes the cycle from the first entry to the
        # last one; the last entry is ``lm_head`` for a tail-on-CPU map.
        model.model.get_submodule(names[0])._placement_hook.prev_module_hook = prev_hook


def _offloaded_tail(model):
    return [f"model.layers.{_LAYERS - 1}", _head_name(model)]


def _forward(model):
    with torch.inference_mode():
        logits = model.model(input_ids=_PROMPT).logits
    assert logits.shape == (1, _PROMPT.shape[-1], _VOCAB)
    assert torch.isfinite(logits).all()
    return logits


def test_requantize_output_repairs_the_offload_chain(quantized_checkpoint):
    """The replacement head owns the hook and no link keeps the detached head."""

    model = _load(quantized_checkpoint)
    tail = _offloaded_tail(model)
    _attach_offload_cycle(model, tail)

    old_head = model.model.get_submodule(tail[-1])
    assert _cpu_offload_hook_of(old_head) is not None
    first_layer_hook = _cpu_offload_hook_of(model.model.get_submodule(tail[0]))
    assert first_layer_hook.prev_module_hook.model is old_head
    _forward(model)

    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    new_head = model.model.get_submodule(tail[-1])
    assert new_head is not old_head
    # The finalizer unregisters the dense weight, leaving the detached head
    # parameterless; chaining to it is exactly the StopIteration in #6348.
    assert not any(True for _ in old_head.parameters())

    new_head_hook = _cpu_offload_hook_of(new_head)
    assert isinstance(new_head_hook, CpuOffload), "the packed replacement got no offload hook"

    first_layer_hook = _cpu_offload_hook_of(model.model.get_submodule(tail[0]))
    assert isinstance(first_layer_hook, CpuOffload)
    prev_hook = first_layer_hook.prev_module_hook
    assert isinstance(prev_hook, UserCpuOffloadHook)
    assert prev_hook.model is new_head
    assert prev_hook.model is not old_head

    for hook in _cpu_offload_hooks(model.model):
        prev = hook.prev_module_hook
        if isinstance(prev, UserCpuOffloadHook):
            assert prev.model is not old_head, "an offload link still points at the detached head"
            assert prev.model is not None


def test_requantize_output_forwards_in_session_with_offload(quantized_checkpoint):
    """The first forward after requantize runs through the repaired chain."""

    model = _load(quantized_checkpoint)
    _attach_offload_cycle(model, _offloaded_tail(model))
    _forward(model)

    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    _forward(model)


def test_plain_requantize_output_is_unaffected(quantized_checkpoint):
    """A model without offload hooks requantizes and forwards as before."""

    model = _load(quantized_checkpoint)
    assert not list(_cpu_offload_hooks(model.model))
    head_name = _head_name(model)
    old_head = model.model.get_submodule(head_name)
    assert _cpu_offload_hook_of(old_head) is None
    _forward(model)

    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    assert model.model.get_submodule(head_name) is not old_head
    assert not list(_cpu_offload_hooks(model.model))
    _forward(model)


def test_tied_requantize_output_repairs_the_offload_chain(tied_quantized_checkpoint):
    """Untying a tied head must move its offload hook, not orphan the chain."""

    model = _load(tied_quantized_checkpoint)
    assert model.model.config.tie_word_embeddings
    tail = _offloaded_tail(model)
    _attach_offload_cycle(model, tail)

    old_head = model.model.get_submodule(tail[-1])
    assert _cpu_offload_hook_of(old_head) is not None
    _forward(model)

    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    new_head = model.model.get_submodule(tail[-1])
    assert new_head is not old_head
    new_head_hook = _cpu_offload_hook_of(new_head)
    assert isinstance(new_head_hook, CpuOffload), "the tied replacement got no offload hook"

    first_layer_hook = _cpu_offload_hook_of(model.model.get_submodule(tail[0]))
    prev_hook = first_layer_hook.prev_module_hook
    assert isinstance(prev_hook, UserCpuOffloadHook)
    assert prev_hook.model is new_head
    assert prev_hook.model is not old_head
    for hook in _cpu_offload_hooks(model.model):
        prev = hook.prev_module_hook
        if isinstance(prev, UserCpuOffloadHook):
            assert prev.model is not old_head
    _forward(model)


def test_tied_untie_moves_the_offload_hook(tied_quantized_checkpoint):
    """The untie step itself must keep the endpoint in the offload cycle."""

    if not torch.cuda.is_available():
        pytest.skip("a CPU-offload device map needs an accelerator for the resident layers")

    from gptqmodel.utils.model import untie_word_embeddings

    model = GPTQModel.load(tied_quantized_checkpoint, placement=PlacementConfig(device="cuda:0"))
    assert model.model.config.tie_word_embeddings
    input_name = model.get_input_embeddings_name()
    assert input_name is not None
    names = [input_name, f"model.layers.{_LAYERS - 1}", _head_name(model)]
    _attach_offload_cycle(model, names, execution_device=torch.device("cuda:0"))
    prompt = _PROMPT.to("cuda:0")
    with torch.inference_mode():
        model.model(input_ids=prompt)

    old_head = model.model.get_submodule(names[-1])
    untie_word_embeddings(model.model)
    new_head = model.model.get_submodule(names[-1])
    assert new_head is not old_head
    assert _cpu_offload_hook_of(new_head) is not None, "untie orphaned the offload hook"

    cycle_prev = _cpu_offload_hook_of(model.model.get_submodule(names[0])).prev_module_hook
    assert isinstance(cycle_prev, UserCpuOffloadHook)
    assert cycle_prev.model is new_head
    assert cycle_prev.model is not old_head

    # Leave the new head where the loader leaves a CPU-mapped endpoint and let
    # the hook onload it for the forward.
    _cpu_offload_hook_of(new_head).init_hook(new_head)
    with torch.inference_mode():
        logits = model.model(input_ids=prompt).logits
    assert logits.shape == (1, prompt.shape[-1], _VOCAB)
    assert torch.isfinite(logits).all()
