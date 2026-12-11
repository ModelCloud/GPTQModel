# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Label collation must match the input padding side, device and container (#7887-#7889)."""

import torch

from gptqmodel.utils.data import collate_data


def _batch(labels):
    return [{
        "input_ids": [[1, 2, 3], [4]],
        "attention_mask": [[1, 1, 1], [1]],
        "labels": labels,
    }]


def test_left_padding_pads_labels_on_the_left_too():
    """A left-padded input needs a left-padded label or the causal target shifts (#7887)."""

    out = collate_data(_batch([[7, 8, 9], [5]]), pad_token_id=0, padding_side="left")
    assert out["input_ids"].tolist() == [[1, 2, 3], [0, 0, 4]]
    assert out["labels"].tolist() == [[7, 8, 9], [-100, -100, 5]]


def test_right_padding_pads_labels_on_the_right():
    out = collate_data(_batch([[7, 8, 9], [5]]), pad_token_id=0, padding_side="right")
    assert out["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert out["labels"].tolist() == [[7, 8, 9], [5, -100, -100]]


def test_tensor_backed_labels_do_not_raise():
    """A tensor label column has no truth value; absence must be tested explicitly (#7888)."""

    out = collate_data(_batch(torch.tensor([[7, 8, 9], [5, 6, 7]])), pad_token_id=0)
    assert out["labels"].tolist() == [[7, 8, 9], [5, 6, 7]]


def test_label_padding_stays_on_the_label_device():
    """Padding must not allocate on CPU for an accelerator batch (#7889)."""

    labels = [torch.tensor([7, 8, 9]), torch.tensor([5])]
    out = collate_data(_batch(labels), pad_token_id=0)
    assert out["labels"].device == labels[0].device
