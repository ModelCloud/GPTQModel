# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal calibration loaders for GPT-QModel's optional binary formats."""

from datashoal import read_arrow_ipc
from datashoal.hf_compat import load_dataset as load_dataset


def _arrow_token_rows(path):
    return read_arrow_ipc(path, columns=["input_ids"])


def load_calibration_documents(corpus, split, count):
    rows = load_dataset(corpus, split=split, streaming=True, readers={".arrow": _arrow_token_rows})
    selected = list(rows.take(count))
    if len(selected) < count:
        raise ValueError(f"{split} holds {len(selected)} sequences, {count} requested")
    return selected
