# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Input handling for `get_dataloader` (issue #3880)."""

from __future__ import annotations

import pytest
from datashoal.hf_compat import Dataset, IterableDataset, IterableDatasetDict

from gptqmodel.utils.data import get_dataloader


class _Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, truncation=False, **kwargs):
        return {"input_ids": [[ord(char) for char in text] for text in texts]}


def test_get_dataloader_default_preprocessor_builds_a_batch():
    dataloader = get_dataloader(
        "ignored",
        "prompt",
        "label",
        _Tokenizer(),
        load_fn=lambda _: Dataset.from_dict({"prompt": ["a"], "label": ["b"]}),
        num_samples=1,
    )

    batches = list(dataloader)
    assert len(batches) == 1
    assert batches[0]["input_ids"].shape[0] == 1
    assert batches[0]["attention_mask"].shape == batches[0]["input_ids"].shape


def test_get_dataloader_rejects_streaming_datasets():
    def load_fn(_):
        streaming = IterableDataset(lambda: iter([{"prompt": "a", "label": "b"}]))
        return IterableDatasetDict({"train": streaming})

    with pytest.raises(TypeError, match="streaming"):
        get_dataloader(
            "ignored",
            "prompt",
            "label",
            _Tokenizer(),
            load_fn=load_fn,
            num_samples=1,
        )


def test_get_dataloader_keeps_evaluation_labels():
    """Collation must not drop the target tokens (#7808)."""

    dataloader = get_dataloader(
        "ignored",
        "prompt",
        "label",
        _Tokenizer(),
        load_fn=lambda _: Dataset.from_dict({"prompt": ["a"], "label": ["b"]}),
        num_samples=1,
    )

    batch = next(iter(dataloader))
    assert "labels" in batch
    assert batch["labels"].tolist() == [[ord("b")]]
    assert batch["labels"].shape[0] == batch["input_ids"].shape[0]


def test_make_data_block_filters_rejected_rows_in_one_pass():
    """A rejected sample must not trigger a linear membership scan (#7809)."""

    from gptqmodel.utils.data import make_data_block

    rows = 4000
    block = make_data_block(
        {"prompt": ["a"] * rows, "label": [""] * rows},
        "prompt",
        "label",
        _Tokenizer(),
        sample_max_len=1024,
        block_max_len=4096,
        add_eos_token=False,
        truncate_prompt=True,
        merge_prompt_label=False,
    )
    assert block["input_ids"] == []
    assert block["labels"] == []
