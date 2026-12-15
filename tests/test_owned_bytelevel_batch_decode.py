# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Owned ByteLevel ``batch_decode`` must match Transformers without the Python walk."""

from __future__ import annotations

from copy import copy
from types import SimpleNamespace

import numpy as np
import torch
from test_package_tokenizer_selection import _write_qwen_bpe
from tokenizers import decoders
from transformers import tokenization_utils_base

from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from gptqmodel.models.ports.native.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor
from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config


class _NativeDecoder:
    def __init__(self, pieces):
        self.pieces = dict(pieces.items())
        self.decoder = decoders.ByteLevel()

    def _try_decode_compact(self, ids):
        if any(type(token_id) is not int or token_id not in self.pieces for token_id in ids):
            return None
        return self.decoder.decode([self.pieces[token_id] for token_id in ids])


def _load(path, monkeypatch):
    path = _write_qwen_bpe(path, "qwen2", "Qwen2Tokenizer")
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: _NativeDecoder)
    return (
        load_hf_tokenizer(path, model_config=load_model_config(path)),
        Qwen2Tokenizer.from_pretrained(path),
    )


def _rows(reference):
    base = reference.encode("ab a", add_special_tokens=False)
    long_row = (base * 64)[:130]
    return [long_row, [reference.eos_token_id, *base], base, []]


def _track_py_obj(monkeypatch):
    calls = []
    original = tokenization_utils_base.to_py_obj

    def track(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(tokenization_utils_base, "to_py_obj", track)
    return calls


def test_batch_decode_matches_reference_without_transformers_walk(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    expected = reference.batch_decode(rows, skip_special_tokens=True)
    tuple_rows = [tuple(row) for row in rows]
    expected_keep = reference.batch_decode(tuple_rows, skip_special_tokens=False)

    calls = _track_py_obj(monkeypatch)
    assert tokenizer.batch_decode(rows, skip_special_tokens=True) == expected
    assert calls == []
    assert tokenizer.batch_decode(tuple_rows, skip_special_tokens=False) == expected_keep
    assert calls == []


def test_processor_post_processing_uses_the_owned_batch_decoder(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    processor = SimpleNamespace(tokenizer=tokenizer)
    expected = reference.batch_decode(rows, skip_special_tokens=True)

    calls = _track_py_obj(monkeypatch)
    actual = Qwen2VLProcessor.post_process_image_text_to_text(
        processor, rows, skip_special_tokens=True
    )
    assert actual == expected
    assert calls == []


def test_batch_decode_falls_back_for_foreign_containers(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    uniform = [rows[0], rows[0]]
    np_rows = np.asarray(uniform, dtype=np.int64)
    expected_np = reference.batch_decode(np_rows, skip_special_tokens=True)
    expected_flat = reference.decode(rows[2])
    calls = _track_py_obj(monkeypatch)

    assert tokenizer.batch_decode(np_rows, skip_special_tokens=True) == expected_np
    assert tokenizer.batch_decode([]) == []
    assert tokenizer.batch_decode(rows[2]) == [expected_flat]
    assert calls


def test_batch_decode_decodes_torch_tensor_rows_directly(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    tensor_rows = torch.tensor([rows[0], rows[0]], dtype=torch.long)
    expected = reference.batch_decode(tensor_rows, skip_special_tokens=True)
    expected_keep = reference.batch_decode(tensor_rows, skip_special_tokens=False)
    calls = _track_py_obj(monkeypatch)

    assert tokenizer.batch_decode(tensor_rows, skip_special_tokens=True) == expected
    assert tokenizer.batch_decode(tensor_rows, skip_special_tokens=False) == expected_keep
    assert calls == []


def test_batch_decode_tensor_cleanup_falls_back(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    tensor_rows = torch.tensor([rows[0], rows[0]], dtype=torch.long)
    for target in (tokenizer, reference):
        target.clean_up_tokenization_spaces = True
        target.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True
    expected = reference.batch_decode(tensor_rows, clean_up_tokenization_spaces=True)
    calls = _track_py_obj(monkeypatch)

    assert tokenizer.batch_decode(
        tensor_rows, clean_up_tokenization_spaces=True
    ) == expected
    assert calls


def test_batch_decode_keeps_the_bpe_cleanup_policy(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    for target in (tokenizer, reference):
        target.clean_up_tokenization_spaces = True
    assert tokenizer.batch_decode(rows) == reference.batch_decode(rows)

    # Opting back into cleanup for BPE must take the Transformers path on both.
    for target in (tokenizer, reference):
        target.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True
    expected = reference.batch_decode(rows, clean_up_tokenization_spaces=True)
    calls = _track_py_obj(monkeypatch)
    assert tokenizer.batch_decode(rows, clean_up_tokenization_spaces=True) == expected
    assert calls


def test_batch_decode_invalidates_with_a_shallow_copy(tmp_path, monkeypatch):
    tokenizer, reference = _load(tmp_path / "checkpoint", monkeypatch)
    rows = _rows(reference)
    assert tokenizer.batch_decode(rows, skip_special_tokens=True) == reference.batch_decode(
        rows, skip_special_tokens=True
    )

    other = copy(tokenizer)
    assert tokenizer._owned_decode is None
    backend = other.backend_tokenizer
    backend.decoder = decoders.Fuse()
    assert tokenizer.batch_decode(rows, skip_special_tokens=True) == [
        backend.decode(row, skip_special_tokens=True) for row in rows
    ]
