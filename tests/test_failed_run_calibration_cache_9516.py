# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Failed quantization must not retain its dense calibration frontier (#9516)."""

from __future__ import annotations

import gc
import string
import weakref
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig
from gptqmodel.looper import module_looper
from gptqmodel.looper.input_cache import InputCache
from gptqmodel.looper.loop_processor import LoopProcessor
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.quantization.config import AutoDtypeCast
from gptqmodel.utils.load_policy import PlacementConfig


_CALIBRATION_TEXTS = [
    "the quick brown fox jumps over the lazy dog",
    "lorem ipsum dolor sit amet",
]


def _tiny_llama(tmp_path: Path):
    """Build a local checkpoint small enough for a real CPU quantization run."""

    torch.manual_seed(1234)
    native = tmp_path / "native"
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    LlamaForCausalLM(config).save_pretrained(native)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        _CALIBRATION_TEXTS,
        trainer=trainers.BpeTrainer(
            vocab_size=128,
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
            initial_alphabet=sorted(set(string.printable)),
        ),
    )
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(native)

    calibration = []
    for text in _CALIBRATION_TEXTS:
        encoded = fast_tokenizer(text, return_tensors="pt")
        calibration.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return native, calibration


@pytest.mark.cpu
def test_failed_quantize_releases_the_retained_calibration_cache(
    tmp_path, monkeypatch
):
    """A held failure must not retain the processor's dense capture frontier."""

    native, calibration = _tiny_llama(tmp_path)
    qmodel = GPTQModel.load(
        str(native),
        quantization=QuantizeConfig(
            bits=4,
            group_size=32,
            desc_act=False,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=False),
            auto_dtype_cast=AutoDtypeCast.OFF,
        ),
        backend=BACKEND.TORCH,
    )
    processors = []
    frontier_refs = []
    frontier_bytes = 0
    original_receive = LoopProcessor.receive_input_cache

    def receive(self, input_cache):
        nonlocal frontier_bytes
        original_receive(self, input_cache)
        cache = self.inputs_cache.unwrap()
        if type(cache) is not InputCache:
            return
        batch_tensors = [tensor for batch in cache.layer_inputs for tensor in batch]
        if not batch_tensors:
            return
        processors.append(self)
        frontier_refs.extend(weakref.ref(tensor) for tensor in batch_tensors)
        frontier_bytes += sum(tensor.numel() * tensor.element_size() for tensor in batch_tensors)

    monkeypatch.setattr(LoopProcessor, "receive_input_cache", receive)

    original_run_layer_stage = module_looper.run_layer_stage

    def fail_after_capture(*args, **kwargs):
        raise RuntimeError("injected mid-layer failure")

    monkeypatch.setattr(module_looper, "run_layer_stage", fail_after_capture)

    with pytest.raises(RuntimeError, match="injected mid-layer failure") as failure:
        qmodel.quantize(
            CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
            backend=BACKEND.GPTQ_TORCH,
        )

    assert processors
    assert frontier_refs
    assert frontier_bytes > 0
    assert failure.value.__traceback__ is not None

    # ``failure`` retains the exception traceback, which retains the failed
    # call's processor list. The dense frontier must still be collectible.
    gc.collect()
    assert all(reference() is None for reference in frontier_refs), (
        f"{frontier_bytes} bytes of calibration tensors remain live through the traceback"
    )
    assert not hasattr(processors[0], "inputs_cache")

    monkeypatch.setattr(module_looper, "run_layer_stage", original_run_layer_stage)
    qmodel.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.GPTQ_TORCH,
    )
    assert qmodel.quantized

    # Keep the original traceback alive through the retry and final check.
    gc.collect()
    assert failure.value.__traceback__ is not None
    assert all(reference() is None for reference in frontier_refs)
    assert all(not hasattr(processor, "inputs_cache") for processor in processors)
