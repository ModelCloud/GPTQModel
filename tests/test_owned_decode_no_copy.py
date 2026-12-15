# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from types import MethodType

import numpy as np
import torch
from test_package_tokenizer_selection import _write_qwen_bpe
from tokenizers import decoders
from transformers import tokenization_utils_base

from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import owned_bytelevel


class _NativeDecoder:
    def __init__(self, pieces):
        self.pieces = dict(pieces.items())
        self.decoder = decoders.ByteLevel()

    def _try_decode_compact(self, ids):
        if any(type(token_id) is not int or token_id not in self.pieces for token_id in ids):
            return None
        return self.decoder.decode([self.pieces[token_id] for token_id in ids])


def _load_qwen(path, monkeypatch):
    path = _write_qwen_bpe(path, "qwen2", "Qwen2Tokenizer")
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: _NativeDecoder)
    return (
        load_hf_tokenizer(path, model_config=load_model_config(path)),
        Qwen2Tokenizer.from_pretrained(path),
    )


def test_warm_exact_flat_ids_bypass_transformers_copy(tmp_path, monkeypatch):
    tokenizer, reference = _load_qwen(tmp_path / "checkpoint", monkeypatch)
    normalizing = []
    to_py_obj = tokenization_utils_base.to_py_obj

    def track(obj):
        normalizing.append(obj)
        return to_py_obj(obj)

    monkeypatch.setattr(tokenization_utils_base, "to_py_obj", track)
    ids = (reference.encode("ab a", add_special_tokens=False) + [reference.eos_token_id]) * 128
    for skip in (False, True):
        expected = reference.decode(ids, skip_special_tokens=skip)
        normalizing.clear()
        assert tokenizer.decode(ids, skip_special_tokens=skip) == expected
        assert len(normalizing) == 1 and normalizing[0] is ids
        normalizing.clear()
        assert tokenizer.decode(ids, skip_special_tokens=skip) == expected
        assert tokenizer.decode(tuple(ids), skip_special_tokens=skip, clean_up_tokenization_spaces=False) == expected
        assert tokenizer.decode([], skip_special_tokens=skip) == ""
        assert normalizing == []

    class CustomIDs(list):
        def __iter__(self):
            return iter(ids[:1])

    for row in ([ids], np.asarray(ids), torch.tensor(ids), [999_999], CustomIDs(ids)):
        expected = reference.decode(row)
        normalizing.clear()
        assert tokenizer.decode(row) == expected
        assert len(normalizing) == 1 and normalizing[0] is row

    def override(self, token_ids, **kwargs):
        assert token_ids == ids and token_ids is not ids
        return "custom decode"

    tokenizer._decode = MethodType(override, tokenizer)
    assert tokenizer.decode(ids) == "custom decode"
    del tokenizer._decode

    lookups = []

    class CustomProvider(type(tokenizer)):
        @property
        def _decode(self):
            lookups.append("decode")
            return MethodType(override, self)

    tokenizer.__class__ = CustomProvider
    assert tokenizer.decode(ids) == "custom decode"
    assert lookups == ["decode"]


def test_backend_shared_by_shallow_copy_disables_no_copy_decode(tmp_path, monkeypatch):
    tokenizer, reference = _load_qwen(tmp_path / "checkpoint", monkeypatch)
    ids = reference.encode("ab a", add_special_tokens=False) * 128
    assert tokenizer.decode(ids) == reference.decode(ids)
    assert tokenizer._owned_decode is not None

    other = copy(tokenizer)
    assert tokenizer._owned_decode is None
    assert other._owned_decode is None
    backend = other.backend_tokenizer
    backend.decoder = decoders.Fuse()
    assert tokenizer.decode(ids) == backend.decode(ids, skip_special_tokens=False)
    assert tokenizer.decode(ids) != reference.decode(ids)


def test_warm_bpe_decode_bypasses_copy_when_cleanup_is_ignored(tmp_path, monkeypatch):
    tokenizer, reference = _load_qwen(tmp_path / "checkpoint", monkeypatch)
    ids = reference.encode("ab a", add_special_tokens=False) * 128
    expected = reference.decode(ids)
    tokenizer.clean_up_tokenization_spaces = True
    normalizing = []
    warnings = []
    to_py_obj = tokenization_utils_base.to_py_obj

    def track(obj):
        normalizing.append(obj)
        return to_py_obj(obj)

    monkeypatch.setattr(tokenization_utils_base, "to_py_obj", track)
    monkeypatch.setattr(owned_bytelevel, "_warn_bpe_cleanup_once", warnings.append)
    assert tokenizer.decode(ids) == expected
    assert len(normalizing) == 1 and normalizing.pop() is ids
    assert len(warnings) == 1 and "Ignoring clean_up_tokenization_spaces=True for BPE tokenizer" in warnings[0]

    row = tuple(ids)
    assert tokenizer.decode(row, clean_up_tokenization_spaces=True) == expected
    assert tokenizer.decode(ids) == expected
    assert normalizing == []
    assert warnings == warnings[:1] * 3

    unknown = [999_999]
    assert tokenizer.decode(unknown) == ""
    assert len(normalizing) == 1 and normalizing.pop() is unknown
    assert warnings == warnings[:1] * 4

    tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True
    assert tokenizer.decode(ids) == expected
    assert len(normalizing) == 1 and normalizing.pop() is ids
    assert len(warnings) == 4
    assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == expected
    assert normalizing == []
    assert len(warnings) == 4
