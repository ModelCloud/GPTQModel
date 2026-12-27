# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for issue #6375: pre-7.0 GPT-QModel INT3 v1 qzeros.

GPT-QModel < 7.0 serialized INT3 v1 qzeros with swapped per-word constants
(word 0 = ``0x24924924``, word 2 = ``0x49249249``). #2763 (first released in
7.0.0) made the loader use the canonical logical-field shift, which is correct
for AutoGPTQ and other third-party checkpoints, but left those GPT-QModel
files decoding garbage with no error.

The loader now recognizes ``meta.quantizer = ["gptqmodel:<version>"]`` below
7.0.0 and restores the canonical v1 words before the normal v1 -> v2
conversion. Third-party checkpoints and 7.0+ checkpoints keep the canonical
path.

Fixtures are synthetic. No published 5.6.12/6.0.3 3-bit checkpoint is
available locally, so the canonical v1 words are re-encoded with the exact
pre-7.0 word offsets documented in the issue.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, QuantizeConfig
from gptqmodel.utils.model import convert_gptq_v1_to_v2_format_module
from gptqmodel.utils.model_dequant import (
    LEGACY_INT3_QZERO_WORD_OFFSETS,
    _correct_gptq_v1_qzeros,
    _correct_legacy_int3_qzeros,
    _revert_gptq_v1_qzeros_correction,
    pack_cols,
)


HIDDEN = 128
INTERMEDIATE = 256
VOCAB = 32
GROUP = 128
BITS = 3
INPUT_IDS = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9]])

# The fixture is a Transformers Llama checkpoint, which keeps the released
# projection spellings. The GPT-QModel Llama port registers and exports the
# canonical runtime spellings.
_LEGACY_TO_CANONICAL = {
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "o_proj": "out",
    "gate_proj": "gate",
    "up_proj": "up",
    "down_proj": "down",
}


def _canonical_export_key(name):
    return ".".join(_LEGACY_TO_CANONICAL.get(part, part) for part in name.split("."))


def _tiny_llama(seed=0):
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
    torch.manual_seed(seed)
    return config, LlamaForCausalLM(config).half()


def _save_tokenizer(directory):
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {
                    "[UNK]": 0,
                    "[BOS]": 1,
                    "[EOS]": 2,
                    # Ordinary words keep the tokenizer "usable" for the
                    # tokenizer-less-checkpoint guard (#6361): a vocabulary of
                    # special tokens only is rejected before loading.
                    "the": 3,
                    "capital": 4,
                    "of": 5,
                    "France": 6,
                    "is": 7,
                    "Paris": 8,
                    "and": 9,
                    "a": 10,
                    "in": 11,
                    "to": 12,
                    "model": 13,
                    "text": 14,
                },
                unk_token="[UNK]",
            )
        ),
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    ).save_pretrained(directory)


def _v2_state(bits=BITS, zero_point=4, seed=0):
    """Pack a tiny Llama and return its logical (v2) state dict."""

    _, model = _tiny_llama(seed)
    for name, linear in list(model.named_modules()):
        if not isinstance(linear, torch.nn.Linear) or name == "lm_head":
            continue
        quant = TorchLinear(
            bits=bits,
            group_size=GROUP,
            desc_act=False,
            sym=True,
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=False,
            format=FORMAT.GPTQ_V2,
        )
        groups = linear.in_features // GROUP
        scales = torch.full((linear.out_features, groups), 0.01, dtype=torch.float16)
        zeros = torch.full((linear.out_features, groups), zero_point, dtype=torch.int32)
        quant.pack_original(linear, scales, zeros)
        model.set_submodule(name, quant)
    return {name: value.clone() for name, value in model.state_dict().items()}


def _canonical_v1_state(v2_state, bits=BITS):
    return {
        name: (
            _revert_gptq_v1_qzeros_correction(value, bits)
            if name.endswith(".qzeros")
            else value
        )
        for name, value in v2_state.items()
    }


def _legacy_v1_state(v2_state):
    """Re-encode logical words exactly as GPT-QModel < 7.0 serialized them."""

    offsets = torch.tensor(LEGACY_INT3_QZERO_WORD_OFFSETS, dtype=torch.int64)
    state = {}
    for name, value in v2_state.items():
        if not name.endswith(".qzeros"):
            state[name] = value
            continue
        words = value.to(torch.int64).reshape(value.shape[0], -1, 3)
        state[name] = ((words - offsets) & 0xFFFFFFFF).reshape(value.shape).to(torch.int32)
    return state


def _save_checkpoint(path, state, *, quantizer=None, fmt=FORMAT.GPTQ, bits=BITS):
    os.makedirs(path, exist_ok=True)
    save_file(
        {name: value.contiguous() for name, value in state.items()},
        os.path.join(path, "model.safetensors"),
        metadata={"format": "pt"},
    )
    quantize_config = {
        "bits": bits,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "method": "gptq",
        "quant_method": "gptq",
        "format": fmt.value,
        "pack_dtype": "int32",
    }
    if quantizer is not None:
        quantize_config["meta"] = {"quantizer": list(quantizer)}
    with open(os.path.join(path, "quantize_config.json"), "w") as handle:
        json.dump(quantize_config, handle)

    config, _ = _tiny_llama()
    config.architectures = ["LlamaForCausalLM"]
    # The plain-HF bridge reads `config.json`, the native loader reads
    # `quantize_config.json`; both must describe the same checkpoint.
    config.quantization_config = dict(quantize_config)
    config.save_pretrained(path)
    _save_tokenizer(path)


def _load(path):
    return GPTQModel.load(
        str(path),
        backend=BACKEND.GPTQ_TORCH,
        device="cpu",
        dtype=torch.float16,
        local_files_only=True,
    )


def _logits(model):
    with torch.inference_mode():
        return model.model(input_ids=INPUT_IDS, use_cache=False).logits.float()


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("int3_6375")
    v2 = _v2_state()
    canonical = _canonical_v1_state(v2)
    legacy = _legacy_v1_state(v2)
    paths = {
        "v2": root / "v2",
        "canonical": root / "canonical",
        "canonical_734": root / "canonical_734",
        "canonical_700": root / "canonical_700",
        "legacy_603": root / "legacy_603",
        "legacy_5612": root / "legacy_5612",
        "legacy_nometa": root / "legacy_nometa",
    }
    _save_checkpoint(paths["v2"], v2, fmt=FORMAT.GPTQ_V2)
    _save_checkpoint(paths["canonical"], canonical)
    _save_checkpoint(paths["canonical_734"], canonical, quantizer=["gptqmodel:7.3.4"])
    _save_checkpoint(paths["canonical_700"], canonical, quantizer=["gptqmodel:7.0.0"])
    _save_checkpoint(paths["legacy_603"], legacy, quantizer=["gptqmodel:6.0.3"])
    _save_checkpoint(paths["legacy_5612"], legacy, quantizer=["gptqmodel:5.6.12"])
    # Same legacy bytes without producer metadata: indistinguishable from a
    # third-party canonical checkpoint, so the canonical path is the only
    # safe choice.
    _save_checkpoint(paths["legacy_nometa"], legacy)
    return paths


@pytest.fixture(scope="module")
def reference_logits(checkpoints):
    return _logits(_load(checkpoints["v2"]))


def test_legacy_int3_checkpoints_load_like_canonical(checkpoints, reference_logits):
    for name in ("canonical", "legacy_603", "legacy_5612"):
        logits = _logits(_load(checkpoints[name]))
        assert torch.equal(logits, reference_logits), name


def test_third_party_and_7x_checkpoints_stay_canonical(checkpoints, reference_logits):
    for name in ("canonical_734", "canonical_700", "legacy_nometa"):
        logits = _logits(_load(checkpoints[name]))
        if name == "legacy_nometa":
            # No producer tag means no correction: the legacy bytes are read
            # with the canonical layout, as they were before this fix.
            assert not torch.equal(logits, reference_logits)
        else:
            assert torch.equal(logits, reference_logits), name


@pytest.mark.parametrize("bits,zero_point", [(4, 8), (8, 128)])
def test_other_bit_widths_ignore_the_legacy_int3_flag(tmp_path, bits, zero_point):
    """A 6.0.3 producer tag must not change canonical 4-bit/8-bit qzeros."""

    v2_state = _v2_state(bits=bits, zero_point=zero_point)
    canonical = _canonical_v1_state(v2_state, bits=bits)
    untagged = tmp_path / "untagged"
    tagged = tmp_path / "tagged"
    _save_checkpoint(untagged, canonical, bits=bits)
    _save_checkpoint(tagged, canonical, quantizer=["gptqmodel:6.0.3"], bits=bits)

    reference = _logits(_load(untagged))
    assert torch.equal(_logits(_load(tagged)), reference)


def test_resave_legacy_checkpoint_writes_canonical_v1(checkpoints, reference_logits, tmp_path):
    model = _load(checkpoints["legacy_603"])
    target = tmp_path / "resaved"
    model.save(str(target))

    saved = load_file(str(target / "model.safetensors"))
    canonical = load_file(str(checkpoints["canonical"] / "model.safetensors"))
    expected_qzeros = {
        _canonical_export_key(name): value
        for name, value in canonical.items()
        if name.endswith(".qzeros")
    }
    assert {name for name in saved if name.endswith(".qzeros")} == set(expected_qzeros)
    for name, value in expected_qzeros.items():
        assert torch.equal(saved[name], value), name

    assert torch.equal(_logits(_load(target)), reference_logits)


def test_legacy_words_are_not_canonical_v1():
    values = torch.randint(0, 1 << BITS, (4, 64), dtype=torch.int32)
    canonical = pack_cols(values, BITS, pack_dtype=torch.int32)
    offsets = torch.tensor(LEGACY_INT3_QZERO_WORD_OFFSETS, dtype=torch.int64)
    # Legacy on-disk = canonical logical words - pre-7.0 word offsets.
    logical = _correct_gptq_v1_qzeros(canonical, BITS)
    logical_words = logical.to(torch.int64).reshape(4, -1, 3)
    legacy = (
        ((logical_words - offsets) & 0xFFFFFFFF)
        .reshape(logical.shape)
        .to(torch.int32)
    )

    assert not torch.equal(legacy, canonical)
    assert torch.equal(_correct_legacy_int3_qzeros(legacy), canonical)


def test_producer_detection():
    def producer(*tags):
        return QuantizeConfig(bits=BITS, meta={"quantizer": list(tags)}).legacy_int3_qzeros_producer()

    assert producer("gptqmodel:5.6.12") == "5.6.12"
    assert producer("gptqmodel:6.0.3") == "6.0.3"
    assert producer("gptqmodel:7.0.0rc1") == "7.0.0rc1"
    assert producer("gptqmodel:7.0.0") is None
    assert producer("gptqmodel:7.3.4") is None
    assert producer("optimum:1.27.0") is None
    assert producer("optimum:1.27.0", "gptqmodel:6.0.3") == "6.0.3"
    assert producer("gptqmodel:6.0.3", "gptqmodel:7.12.4") == "6.0.3"
    assert producer("gptqmodel:not-a-version") is None
    assert QuantizeConfig(bits=BITS, meta={}).legacy_int3_qzeros_producer() is None
    assert QuantizeConfig(bits=BITS, meta=None).legacy_int3_qzeros_producer() is None


def _module_with_qzeros(bits, qzeros):
    module = TorchLinear(
        bits=bits,
        group_size=GROUP,
        desc_act=False,
        sym=True,
        in_features=HIDDEN,
        out_features=HIDDEN,
        bias=False,
        format=FORMAT.GPTQ_V2,
    )
    module.qzeros.data.copy_(qzeros)
    return module


def test_conversion_flag_is_int3_only():
    for bits in (4, 8):
        values = torch.randint(0, 1 << bits, (1, 128), dtype=torch.int32)
        canonical = pack_cols(values, bits, pack_dtype=torch.int32)
        expected = _correct_gptq_v1_qzeros(canonical, bits)

        plain = _module_with_qzeros(bits, canonical)
        convert_gptq_v1_to_v2_format_module(plain, bits, torch.int32)

        flagged = _module_with_qzeros(bits, canonical)
        convert_gptq_v1_to_v2_format_module(
            flagged, bits, torch.int32, legacy_int3_producer="6.0.3"
        )

        assert torch.equal(plain.qzeros, expected)
        assert torch.equal(flagged.qzeros, expected)


def test_conversion_flag_restores_legacy_int3():
    values = torch.randint(0, 1 << BITS, (1, 128), dtype=torch.int32)
    canonical = pack_cols(values, BITS, pack_dtype=torch.int32)
    logical = _correct_gptq_v1_qzeros(canonical, BITS)
    offsets = torch.tensor(LEGACY_INT3_QZERO_WORD_OFFSETS, dtype=torch.int64)
    words = logical.to(torch.int64).reshape(1, -1, 3)
    legacy = ((words - offsets) & 0xFFFFFFFF).reshape(logical.shape).to(torch.int32)

    # Without producer metadata the canonical path is unchanged.
    plain = _module_with_qzeros(BITS, legacy)
    convert_gptq_v1_to_v2_format_module(plain, BITS, torch.int32)
    assert not torch.equal(plain.qzeros, logical)

    flagged = _module_with_qzeros(BITS, legacy)
    convert_gptq_v1_to_v2_format_module(
        flagged, BITS, torch.int32, legacy_int3_producer="6.0.3"
    )
    assert torch.equal(flagged.qzeros, logical)


def test_plain_hf_bridge_restores_legacy_int3(checkpoints, reference_logits):
    pytest.importorskip("optimum")
    from transformers import AutoModelForCausalLM

    def hf_logits(name):
        model = AutoModelForCausalLM.from_pretrained(
            str(checkpoints[name]),
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        with torch.inference_mode():
            return model(input_ids=INPUT_IDS, use_cache=False).logits.float()

    canonical = hf_logits("canonical")
    legacy = hf_logits("legacy_603")
    assert torch.equal(canonical, reference_logits)
    assert torch.equal(legacy, reference_logits)


def test_plain_hf_resave_retags_the_converted_checkpoint(
    checkpoints, reference_logits, tmp_path
):
    """Canonical words must not be republished under the old producer tag."""

    pytest.importorskip("optimum")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoints["legacy_603"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    target = tmp_path / "hf_resaved"
    model.save_pretrained(str(target))

    with open(target / "config.json") as handle:
        quantization_config = json.load(handle)["quantization_config"]
    quantizer = quantization_config.get("meta", {}).get("quantizer", [])
    assert not any(str(tag).startswith("gptqmodel:6.") for tag in quantizer)

    reloaded = AutoModelForCausalLM.from_pretrained(
        str(target),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    with torch.inference_mode():
        logits = reloaded(input_ids=INPUT_IDS, use_cache=False).logits.float()
    assert torch.equal(logits, reference_logits)
