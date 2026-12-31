# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A reselected portable kernel must rebuild a deferred symmetric ``qzeros``.

``_hf_legacy_qzeros_quant_linear`` defers a symmetric checkpoint's ``qzeros``
so Transformers' core loader does not compare the legacy floor width with the
current buffer, and ``_materialize_hf_sym_qzeros`` rebuilds it after the load.

The rebuild keys "this kernel owns its zero point" off ``qzeros`` not being a
registered buffer, which describes Marlin (it packs the zero point into a
``Parameter`` the words never feed). ``_reselect_offloaded_marlin_kernels``
swaps such a layer to a portable Torch kernel by assigning ``__class__``, so
the replacement inherits Marlin's ``Parameter``. When the loader left that
parameter on ``meta`` (a deferred ``qzeros`` is absent from the offload map,
so nothing materializes it) the rebuild replaced it with a zero-length
parameter and the Torch kernel failed on the first forward:

    IndexError: Dimension out of range (expected to be in range of [-2, 1],
    but got 2)

from ``qzeros.unsqueeze(2)`` in ``TorchLinear._decode_qzeros``.
"""

import json
import os

import torch
from torch import nn

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear import GPTQQuantLinear, qzeros_standard_shape
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import _materialize_hf_sym_qzeros


BITS = 4
GROUP = 32
HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 32


def _legacy_quantize_config():
    return {
        "bits": BITS,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "meta": {
            "quantizer": ["gptqmodel:5.1.0-dev"],
            "v2": False,
            "v2_alpha": 0.25,
        },
    }


def _build_legacy_checkpoint(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from tests.legacy_llama_checkpoint import write_legacy_llama_weights
    from tests.tiny_tokenizer import write_tiny_tokenizer

    base = tmp_path / "base"
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(base)
    # #6361 rejects a tokenizer that cannot encode ordinary text, so ship the
    # shared byte-level BPE instead of a three-token WordLevel model.
    write_tiny_tokenizer(base, vocab_size=VOCAB)

    wrapped = GPTQModel.load(
        str(base),
        quantization=QuantizeConfig(
            bits=BITS, group_size=GROUP, desc_act=False, sym=True, placement=PlacementConfig(device="cpu")
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
                    "attention_mask": torch.ones((1, 8), dtype=torch.long),
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    current = tmp_path / "current"
    wrapped.save(str(current))

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    for name in os.listdir(current):
        source = current / name
        if name.endswith(".json"):
            with open(source, encoding="utf-8") as handle:
                payload = json.load(handle)
            if name == "quantize_config.json":
                payload = _legacy_quantize_config()
            elif name == "config.json":
                payload["quantization_config"] = {
                    **_legacy_quantize_config(),
                    "backend": "auto",
                }
            with open(legacy / name, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        elif name.endswith(".safetensors"):
            write_legacy_llama_weights(source, legacy / name)
        elif source.is_file():
            (legacy / name).write_bytes(source.read_bytes())
    return legacy


def _loaded_layer(tmp_path):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(_build_legacy_checkpoint(tmp_path))
    )
    layer = next(
        module
        for module in model.modules()
        if isinstance(module, GPTQQuantLinear) and "qzeros" in module._buffers
    )
    return model, layer


def test_reselected_portable_kernel_rebuilds_the_deferred_qzeros(tmp_path):
    """Marlin's inherited ``Parameter`` must become the Torch kernel's buffer."""

    model, layer = _loaded_layer(tmp_path)
    shape = tuple(layer.qzeros.shape)

    # What `_switch_quant_linear_class(MarlinLinear -> TorchLinear)` leaves
    # behind: Marlin registers its zero point as a Parameter, and the deferral
    # cleared the buffer. The loader never materialized the deferred tensor, so
    # it is still the constructor's meta placeholder.
    del layer._buffers["qzeros"]
    layer.qzeros = nn.Parameter(
        torch.empty(shape, dtype=torch.int32, device="meta"), requires_grad=False
    )
    layer._HF_DEFER_SYM_QZEROS = True

    _materialize_hf_sym_qzeros(model)

    assert layer._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" in layer._buffers
    assert tuple(layer.qzeros.shape) == qzeros_standard_shape(
        layer.in_features,
        layer.out_features,
        layer.group_size,
        layer.bits,
        layer.pack_dtype_bits,
    )
    # The kernel decodes the buffer on the first forward; an empty parameter
    # raised `IndexError` here.
    dequantized = layer.dequantize_weight()
    assert tuple(dequantized.shape) == (layer.out_features, layer.in_features)
    assert torch.isfinite(dequantized.float()).all()


def test_reselected_portable_kernel_still_keeps_the_checkpoint_width(tmp_path):
    """The rebuild uses the kernel's own packed geometry, not Marlin's tile."""

    model, layer = _loaded_layer(tmp_path)
    expected = qzeros_standard_shape(
        layer.in_features,
        layer.out_features,
        layer.group_size,
        layer.bits,
        layer.pack_dtype_bits,
    )
    assert tuple(layer.qzeros.shape) == expected

    del layer._buffers["qzeros"]
    # A wider placeholder (the legacy floor width is one column short for some
    # shapes) must not leak into the rebuilt buffer.
    layer.qzeros = nn.Parameter(
        torch.empty((expected[0], expected[1] + 1), dtype=torch.int32, device="meta"),
        requires_grad=False,
    )
    layer._HF_DEFER_SYM_QZEROS = True

    _materialize_hf_sym_qzeros(model)

    assert tuple(layer.qzeros.shape) == expected
    assert torch.isfinite(layer.dequantize_weight().float()).all()
