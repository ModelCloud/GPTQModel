# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""A v1 ``checkpoint_format`` label must not convert v2 ``qzeros`` bytes twice.

``checkpoint_format`` (and the ``qzeros_format`` marker that travels with it)
is a *trusted* label: nothing compares it with the tensors it describes. A
publisher that rewrote ``qzeros`` to the v2/logical words without updating the
sidecar therefore produces a file whose label promises ``zero_point - 1`` while
the tensor already holds ``zero_point``. The loader converts it a second time,
so every zero point lands one step high -- small enough to read as ordinary
quantization error, which is why it goes unnoticed.

The v1 and v2 encodings of a symmetric checkpoint differ by exactly one in
every field, and only one of them is the midpoint:

    4-bit v1 stored word   0x77777777   (zero_point - 1)
    4-bit v2 logical word  0x88888888   (zero_point)

So a uniform midpoint word under a v1 label is proof the label is wrong. The
loader keeps the words, records the layout as v2, and reports the mislabel once
per model with the fix to apply at the source.
"""

import json
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from gptqmodel import BACKEND
from gptqmodel.nn_modules.qlinear import (
    qzeros_bytes_already_v2_under_a_v1_label,
    qzeros_symmetric_word,
    qzeros_word_for_dtype,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.config import META_FIELD_EXPORT_ID
from gptqmodel.utils.load_policy import PlacementConfig


IN_FEATURES = 32
OUT_FEATURES = 8
GROUP = 32
BITS = 4
V1_WORD = qzeros_symmetric_word(BITS, 32, stored=True) & 0xFFFFFFFF
V2_WORD = qzeros_symmetric_word(BITS, 32, stored=False) & 0xFFFFFFFF
SYNTHETIC_EXPORT_ID = "mislabelled-qzeros-fixture-export"


def _build(*, sym=True, bits=BITS, fmt=FORMAT.GPTQ, pack_dtype=torch.int32):
    return TorchLinear(
        bits=bits,
        group_size=GROUP,
        sym=sym,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        pack_dtype=pack_dtype,
        backend=BACKEND.GPTQ_TORCH,
        bias=False,
        register_buffers=True,
        format=fmt,
    )


def _with_word(module, word):
    module.qzeros.data.fill_(qzeros_word_for_dtype(word, module.qzeros.dtype))
    return module


def _state_with(module, word, fmt_code):
    state = module.state_dict()
    state["qzeros"] = torch.full_like(
        state["qzeros"], qzeros_word_for_dtype(word, torch.int32), dtype=torch.int32
    )
    state["qzeros_format"] = torch.tensor([fmt_code], dtype=torch.int64)
    return state


def _first_word(module):
    return int(module.qzeros.reshape(-1)[0].item()) & 0xFFFFFFFF


class _OnceRecorder:
    """Stand-in for logbar's ``log`` that records ``once`` messages."""

    def __init__(self):
        self.messages = []
        self.warn = self
        self.info = self

    def once(self, message, *args, **kwargs):
        self.messages.append(str(message))

    def __call__(self, message, *args, **kwargs):
        self.messages.append(str(message))


# --------------------------------------------------------------------------
# The predicate: only an unambiguous midpoint under a v1 label is a verdict
# --------------------------------------------------------------------------


def test_a_v2_word_under_a_v1_label_is_detected():
    module = _with_word(_build(), V2_WORD)

    assert qzeros_bytes_already_v2_under_a_v1_label(module) == V2_WORD


# ``TorchLinear`` is the portable kernel that accepts a narrow pack dtype, so
# the predicate has to work for every width it supports. A narrower buffer
# holds the packed word *sign-extended* (``0x8888`` is stored as ``-30584``),
# so a comparison that widens to int64 and masks to 32 bits sees ``0xFFFF8888``
# and never matches -- which silently disabled the check for int8/int16.
@pytest.mark.parametrize("pack_dtype", [torch.int32, torch.int16, torch.int8])
def test_a_v2_word_is_detected_in_every_pack_dtype(pack_dtype):
    module = _build(pack_dtype=pack_dtype)
    pack_bits = 8 * module.qzeros.element_size()
    logical = qzeros_symmetric_word(BITS, pack_bits, stored=False)
    stored = qzeros_symmetric_word(BITS, pack_bits, stored=True)

    _with_word(module, logical)
    assert qzeros_bytes_already_v2_under_a_v1_label(module) == logical & 0xFFFFFFFF

    # The correct v1 word for the same width must still be silent.
    _with_word(module, stored)
    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


@pytest.mark.parametrize("pack_dtype", [torch.int32, torch.int16, torch.int8])
def test_a_narrow_pack_dtype_keeps_its_words_when_mislabelled(pack_dtype):
    """The end-to-end consequence: no silent +1 shift for int8/int16 either."""

    from gptqmodel.utils.model import convert_gptq_v1_to_v2_format_module

    module = _build(pack_dtype=pack_dtype)
    pack_bits = 8 * module.qzeros.element_size()
    logical = qzeros_symmetric_word(BITS, pack_bits, stored=False)
    _with_word(module, logical)

    convert_gptq_v1_to_v2_format_module(module)

    # Compare at the buffer's own width: a narrow dtype stores the word
    # sign-extended, so a 32-bit mask would see ``0xFFFF8888``.
    width_mask = (1 << pack_bits) - 1
    assert int(module.qzeros.reshape(-1)[0].item()) & width_mask == logical & width_mask
    assert getattr(module, "_qzeros_v2_word_under_v1_label", None) == logical & 0xFFFFFFFF


def test_a_correct_v1_word_is_not_flagged():
    module = _with_word(_build(), V1_WORD)

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


def test_a_data_dependent_table_is_not_flagged():
    """A real per-group zero point is not a uniform word and carries no verdict."""

    module = _with_word(_build(), V2_WORD)
    module.qzeros.data[:, 0] = qzeros_word_for_dtype(V1_WORD, module.qzeros.dtype)

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


def test_an_asymmetric_module_is_not_flagged():
    """``sym=False`` has a data-dependent zero point, so no word is 'the' answer."""

    module = _with_word(_build(sym=False), V2_WORD)

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


def test_a_float_buffer_is_not_flagged():
    """``TorchAtenLinear``/``TorchFusedLinear`` hold int4pack affine offsets."""

    module = _build()
    del module._buffers["qzeros"]
    module.register_buffer("qzeros", torch.zeros(OUT_FEATURES, 1, dtype=torch.float32))

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


def test_a_meta_tensor_is_not_flagged():
    module = _build()
    del module._buffers["qzeros"]
    module.register_buffer(
        "qzeros", torch.empty(OUT_FEATURES, 1, dtype=torch.int32, device="meta")
    )

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


def test_a_planar_module_is_not_flagged():
    """Planar ``gptq_p`` words are logical for every kernel, so there is no shift."""

    module = _with_word(_build(), V2_WORD)
    module.format = FORMAT.GPTQ_P

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


def test_a_non_continuous_width_is_not_flagged():
    """The midpoint words only exist for 2/4/8-bit continuous packing."""

    # A real 3-bit module needs ``out_features % 32 == 0``; set the width on a
    # 4-bit module to exercise the guard itself.
    module = _with_word(_build(), V2_WORD)
    module.bits = 3

    assert qzeros_bytes_already_v2_under_a_v1_label(module) is None


# --------------------------------------------------------------------------
# The load path: keep the words, record the layout, report the mislabel
# --------------------------------------------------------------------------


def test_a_mislabelled_state_dict_keeps_its_words():
    """A v1 marker over v2 bytes must not be converted a second time.

    Converting ``0x88888888`` adds one to every field and lands on
    ``0x99999999``, i.e. every zero point one step high.
    """

    module = _build()
    module.load_state_dict(_state_with(module, V2_WORD, 1))

    assert _first_word(module) == V2_WORD
    assert module.qzero_format() == 2


def test_a_correct_v1_state_dict_still_converts():
    """The v1 convention is still honoured when the bytes really are v1."""

    module = _build()
    module.load_state_dict(_state_with(module, V1_WORD, 1))

    assert _first_word(module) == V2_WORD
    assert module.qzero_format() == 2


def test_the_mislabel_is_reported_once_for_the_whole_model(monkeypatch):
    """One warning naming every offender, not one per layer."""

    from gptqmodel.utils import model as model_mod

    recorder = _OnceRecorder()
    monkeypatch.setattr(model_mod, "log", recorder)

    holder = torch.nn.Module()
    for index in range(3):
        child = _build()
        child.load_state_dict(_state_with(child, V2_WORD, 1))
        holder.add_module(f"proj{index}", child)

    model_mod._warn_about_qzeros_format_labels(holder)

    assert len(recorder.messages) == 1, recorder.messages
    message = recorder.messages[0]
    assert "0x88888888" in message
    assert "gptq_v2" in message, "the warning must name the fix"
    assert all(f"proj{index}" in message for index in range(3)), message


def test_a_correct_v1_checkpoint_is_not_reported(monkeypatch):
    from gptqmodel.utils import model as model_mod

    recorder = _OnceRecorder()
    monkeypatch.setattr(model_mod, "log", recorder)

    holder = torch.nn.Module()
    child = _build()
    child.load_state_dict(_state_with(child, V1_WORD, 1))
    holder.add_module("proj", child)

    model_mod._warn_about_qzeros_format_labels(holder)

    mislabel = [m for m in recorder.messages if "checkpoint_format" in m]
    assert mislabel == [], "a correct v1 checkpoint must not be reported"


# --------------------------------------------------------------------------
# End to end through the HF bridge, which is where the bug was measured
# --------------------------------------------------------------------------


def _quantized_checkpoint(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel import CalibrationConfig, GPTQModel
    from gptqmodel.quantization import QuantizeConfig
    from tests.tiny_tokenizer import write_tiny_tokenizer

    base = tmp_path / "base"
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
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
    write_tiny_tokenizer(base, vocab_size=32)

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
    return current


def _mislabelled_copy(current, destination):
    """Copy ``current``, rewriting every ``qzeros`` to the v2 word under a v1 label.

    The copy keeps a single synthetic export identity in every shard header and
    config sidecar so the HF bridge identity guard accepts it and the load
    reaches the qzeros label/word handling under test.
    """

    destination.mkdir()
    for name in os.listdir(current):
        source = current / name
        if name.endswith(".safetensors"):
            with safe_open(str(source), framework="pt") as handle:
                metadata = dict(handle.metadata() or {})
            metadata[META_FIELD_EXPORT_ID] = SYNTHETIC_EXPORT_ID
            tensors = load_file(str(source))
            for key in list(tensors):
                if key.endswith("qzeros"):
                    tensor = tensors[key]
                    tensors[key] = torch.full_like(
                        tensor, qzeros_word_for_dtype(V2_WORD, tensor.dtype), dtype=tensor.dtype
                    )
            save_file(tensors, str(destination / name), metadata=metadata)
        elif name.endswith(".json"):
            with open(source, encoding="utf-8") as handle:
                payload = json.load(handle)
            if name == "quantize_config.json":
                payload["checkpoint_format"] = "gptq"
                payload.setdefault("meta", {})[META_FIELD_EXPORT_ID] = SYNTHETIC_EXPORT_ID
            elif name == "config.json" and "quantization_config" in payload:
                payload["quantization_config"]["checkpoint_format"] = "gptq"
                payload["quantization_config"].setdefault("meta", {})[META_FIELD_EXPORT_ID] = SYNTHETIC_EXPORT_ID
            with open(destination / name, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        elif source.is_file():
            (destination / name).write_bytes(source.read_bytes())
    return destination


def _loaded_qzeros_words(path):
    from transformers import AutoModelForCausalLM

    from gptqmodel.nn_modules.qlinear import GPTQQuantLinear

    model = AutoModelForCausalLM.from_pretrained(str(path))
    words = set()
    for _, module in model.named_modules():
        if isinstance(module, GPTQQuantLinear) and "qzeros" in getattr(module, "_buffers", {}):
            words.add(int(module.qzeros.reshape(-1)[0].item()) & 0xFFFFFFFF)
    return words


def test_an_hf_checkpoint_mislabelled_as_v1_keeps_its_words(tmp_path):
    """The measured defect: a v1 label over v2 bytes loaded as ``0x99999999``."""

    current = _quantized_checkpoint(tmp_path)
    assert _loaded_qzeros_words(current) == {V2_WORD}

    mislabelled = _mislabelled_copy(current, tmp_path / "mislabelled")

    assert _loaded_qzeros_words(mislabelled) == {V2_WORD}
