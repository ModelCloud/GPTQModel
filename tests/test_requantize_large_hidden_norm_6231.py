# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Requantizing an output head must survive a disk-offloaded final norm.

#6231: with ``offload_to_disk=True`` (the default) the requantize loop
disk-offloads the base modules except the requested endpoints. A final norm
larger than the 4 KiB small-module skip is replaced by meta tensors behind an
accelerate disk-offload hook. Before the output-head stage,
``lm_head_pre_quantize_generate_hook`` calls ``pre_quantize`` on that norm; a
loaded checkpoint has no lazy turtle source, so the shell materializer fell
through to ``Module.to()`` on meta tensors and raised
``NotImplementedError: Cannot copy out of meta tensor``.

The norm is 4096 bytes for ``hidden_size=2048`` in BF16/FP16, so the existing
small-model tests never crossed the threshold. This test uses an untied
Qwen2 model with ``hidden_size=2304`` (4608 bytes in BF16, 9216 in FP32).
"""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, PlacementConfig, QuantizeEmbed
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import QuantizeConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


HIDDEN_SIZE = 2304
VOCAB_SIZE = 128
INTERMEDIATE_SIZE = 64
GROUP_SIZE = 32
SMALL_MODULE_OFFLOAD_BYTES = 4 * 1024


def _untied_qwen2_dir(path):
    """Save a one-layer untied Qwen2 model whose final norm exceeds 4 KiB."""

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    Qwen2ForCausalLM(config).save_pretrained(path)
    write_tiny_tokenizer(path, vocab_size=VOCAB_SIZE)


def _calibration_rows(count=4, length=24):
    """Pre-tokenized calibration rows; no tokenizer is needed for this path."""

    generator = torch.Generator().manual_seed(1)
    return [
        {
            "input_ids": torch.randint(0, VOCAB_SIZE, (1, length), generator=generator),
            "attention_mask": torch.ones(1, length, dtype=torch.long),
        }
        for _ in range(count)
    ]


def _quantized_checkpoint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _untied_qwen2_dir(str(source))

    model = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(bits=4, group_size=GROUP_SIZE, desc_act=False),
        placement=PlacementConfig(device="cpu"),
    )
    model.quantize(CalibrationConfig(dataset=_calibration_rows(), batch_size=1))

    checkpoint = tmp_path / "quantized"
    model.save(str(checkpoint))
    return checkpoint


def _set_endpoint_dynamic(model):
    dynamic = dict(model.quantize_config.dynamic or {})
    for name in (
        model.get_input_embeddings_name(),
        model.get_output_embeddings_name() or model.lm_head,
    ):
        dynamic[name] = {
            "bits": 4,
            "group_size": GROUP_SIZE,
            "sym": True,
            "desc_act": False,
        }
    model.quantize_config.dynamic = dynamic


def test_requantize_output_head_with_final_norm_above_disk_offload_threshold(tmp_path):
    """The loaded norm is restored from its disk bundle before the head stage."""

    checkpoint = _quantized_checkpoint(tmp_path)
    model = GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)

    # The regression only exists when the run disk-offloads the final norm.
    assert model.quantize_config.offload.enabled is True
    norm = model.model.model.norm
    norm_bytes = norm.weight.numel() * norm.weight.element_size()
    assert norm_bytes > SMALL_MODULE_OFFLOAD_BYTES, (
        f"final norm is only {norm_bytes} bytes; it would stay resident and "
        "this test would not cover the disk-offload path"
    )
    assert not norm.weight.is_meta

    _set_endpoint_dynamic(model)
    model.requantize(
        CalibrationConfig(dataset=_calibration_rows(), batch_size=1),
        embed=QuantizeEmbed.OUTPUT,
        backend=BACKEND.TORCH,
    )

    output_head = model.get_output_embeddings()
    assert isinstance(output_head, BaseQuantLinear)
    for name, tensor in output_head.state_dict().items():
        assert not tensor.is_meta, f"output head retained meta tensor `{name}`"
    assert not norm.weight.is_meta, "final norm was left on the meta device"

    # The in-session model must be runnable, not merely past the crash point.
    with torch.no_grad():
        logits = model.model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits
    assert logits.shape == (1, 4, VOCAB_SIZE)
    assert torch.isfinite(logits).all()
