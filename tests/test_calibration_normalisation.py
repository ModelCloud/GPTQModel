# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Calibration input normalisation and validation contracts (issue #4194)."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.utils.attn_mask import normalize_seq_mask
from gptqmodel.utils.calibration import prepare_calibration_dataset


MAX_POSITIONS = 128


class _Tokenizer:
    pad_token_id = 0
    padding_side = "right"
    truncation_side = "right"

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{int(token)}" for token in ids)


def _qmodel(*, support_batch_quantize: bool = True, max_positions: int = MAX_POSITIONS):
    return SimpleNamespace(
        tokenizer=_Tokenizer(),
        support_batch_quantize=support_batch_quantize,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=max_positions)),
    )


def _prepare(
    dataset,
    *,
    support_batch_quantize: bool = True,
    max_positions: int = MAX_POSITIONS,
    **kwargs,
):
    kwargs.setdefault("batch_size", 1)
    kwargs.setdefault("calibration_data_min_length", 0)
    return prepare_calibration_dataset(
        _qmodel(
            support_batch_quantize=support_batch_quantize,
            max_positions=max_positions,
        ),
        dataset,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Defect 1: [B, T, T] masks must be treated as per-row causal masks.
# ---------------------------------------------------------------------------


def test_normalize_seq_mask_handles_3d_causal_square():
    causal = torch.tril(torch.ones(2, 5, 5, dtype=torch.bool))

    keep = normalize_seq_mask(causal)

    assert keep.shape == (2, 5)
    assert keep.tolist() == [[True] * 5, [True] * 5]


def test_3d_causal_attention_mask_keeps_every_real_token():
    seq_len = 16
    input_ids = torch.arange(1, seq_len + 1).unsqueeze(0)
    causal = torch.tril(torch.ones(1, seq_len, seq_len, dtype=torch.long))

    prepared = _prepare([{"input_ids": input_ids, "attention_mask": causal}])

    # Reference: a full causal lower triangle has a real token at every
    # position, so the collapsed keep-mask is all ones.
    assert prepared[0]["attention_mask"].tolist() == [[1] * seq_len]


def test_3d_causal_attention_mask_preserves_interior_masked_positions():
    seq_len = 5
    # Interior zeros describe a caller-built mask, not tokenizer padding, so
    # they survive the pre-padded-row strip from #4889 (edge padding does not).
    keep = torch.tensor([True, False, True, True, False])
    causal = torch.zeros((1, seq_len, seq_len), dtype=torch.bool)
    for query_idx in range(seq_len):
        causal[0, query_idx] = keep & (torch.arange(seq_len) <= query_idx)

    prepared = _prepare(
        [
            {
                "input_ids": torch.tensor([[1, 2, 3, 0, 0]]),
                "attention_mask": causal,
            }
        ]
    )

    assert prepared[0]["attention_mask"].tolist() == [[1, 0, 1, 1, 0]]


# ---------------------------------------------------------------------------
# Defect 2: min-length filtering is per row and counts only real tokens.
# ---------------------------------------------------------------------------


def test_min_length_filters_each_row_by_real_token_count():
    long_ids = list(range(1, 21))
    short_ids = [31, 32, 33] + [0] * 17
    dataset = [
        {
            "input_ids": [long_ids, short_ids],
            "attention_mask": [[1] * 20, [1, 1, 1] + [0] * 17],
        }
    ]

    prepared = _prepare(dataset, calibration_data_min_length=10)

    assert len(prepared) == 1
    assert prepared[0]["input_ids"].tolist() == [long_ids]
    assert prepared[0]["attention_mask"].tolist() == [[1] * 20]


def test_min_length_does_not_count_padding_as_real_tokens():
    dataset = [
        {
            "input_ids": [[7, 7, 7] + [0] * 30],
            "attention_mask": [[1, 1, 1] + [0] * 30],
        }
    ]

    assert _prepare(dataset, calibration_data_min_length=10) == []


def test_min_length_drops_an_item_when_no_row_survives():
    dataset = [
        {
            "input_ids": [[1, 2, 3, 0], [4, 5, 6, 7]],
            "attention_mask": [[1, 1, 1, 0], [1, 1, 1, 1]],
        }
    ]

    assert _prepare(dataset, calibration_data_min_length=10) == []


def test_min_length_filter_keeps_independent_ragged_rows_in_unbatched_items():
    dataset = [
        {
            "input_ids": [list(range(1, 21)), [31, 32, 33, 34, 35, 36, 37, 38] + [0] * 12],
            "attention_mask": [[1] * 20, [1] * 8 + [0] * 12],
        }
    ]

    prepared = _prepare(
        dataset,
        support_batch_quantize=False,
        calibration_data_min_length=5,
        max_positions=10,
    )

    # Both rows survive and use their actual lengths in separate forwards.
    assert [batch["input_ids"].tolist() for batch in prepared] == [
        [list(range(1, 11))],
        [[31, 32, 33, 34, 35, 36, 37, 38]],
    ]
    assert [batch["attention_mask"].tolist() for batch in prepared] == [[[1] * 10], [[1] * 8]]


@pytest.mark.parametrize("support_batch_quantize", [False, True])
def test_configured_batch_size_counts_rows_inside_tokenizer_items(support_batch_quantize):
    rows = [
        {"input_ids": [[1, 2], [3, 4], [5, 6]]},
        {"input_ids": [[7, 8], [9, 10]]},
    ]
    batches = _prepare(rows, support_batch_quantize=support_batch_quantize, batch_size=1)

    assert [batch["input_ids"].tolist() for batch in batches] == [
        [[1, 2]], [[3, 4]], [[5, 6]], [[7, 8]], [[9, 10]],
    ]

# ---------------------------------------------------------------------------
# Defect 3: validation gaps.
# ---------------------------------------------------------------------------


def test_unknown_calibration_sort_is_rejected():
    dataset = [{"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]}]

    with pytest.raises(ValueError, match="calibration_dataset_sort"):
        _prepare(dataset, calibration_dataset_sort="descending")


def test_numpy_integer_token_list_is_accepted():
    np = pytest.importorskip("numpy")
    sample = list(np.array([1, 2, 3], dtype=np.int64))

    prepared = _prepare([sample])

    assert prepared[0]["input_ids"].tolist() == [[1, 2, 3]]
    assert prepared[0]["attention_mask"].tolist() == [[1, 1, 1]]


def test_torch_scalar_token_list_is_accepted():
    sample = [torch.tensor(1), torch.tensor(2), torch.tensor(3)]

    prepared = _prepare([sample])

    assert prepared[0]["input_ids"].tolist() == [[1, 2, 3]]


def test_nested_token_id_list_is_accepted():
    prepared = _prepare([[[1, 2, 3]]])

    assert prepared[0]["input_ids"].tolist() == [[1, 2, 3]]
    assert prepared[0]["attention_mask"].tolist() == [[1, 1, 1]]


@pytest.mark.parametrize(
    "sample",
    [
        # Only a zero-ROW item is structural. A zero-COLUMN row (including the
        # 1-D empty tensor below, which becomes `(1, 0)`) is a too-short sample
        # that the min-length filter drops; see test_calibration_empty_text_4306.
        torch.empty(0, 8, dtype=torch.long),
    ],
)
def test_empty_token_tensor_raises_a_clear_error(sample):
    with pytest.raises(ValueError, match="empty"):
        _prepare([sample])


def test_float_token_ids_are_rejected_instead_of_truncated():
    with pytest.raises(ValueError, match="integers"):
        _prepare([torch.tensor([[1.0, 2.0, 3.0]])])


def test_nullable_chat_source_falls_back_to_text_in_columnar_data():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from gptqmodel.models.ports.runtime import TokenizersBackend

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        pad_token="[UNK]",
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message.content }}{% endfor %}",
    )
    qmodel = SimpleNamespace(tokenizer=tokenizer)
    rows = {
        "messages": [[{"role": "user", "content": "hello"}], None],
        "text": [None, "hello world"],
    }

    batches = prepare_calibration_dataset(qmodel, rows, calibration_data_min_length=0)

    assert [batch["input_ids"].tolist() for batch in batches] == [[[1]], [[1, 2]]]


@pytest.mark.parametrize("mask", [[1, 1, 1, 0], [0, 1, 1, 2]])
def test_user_attention_mask_cannot_use_internal_prefix_count_width(mask):
    row = {"input_ids": [10, 11, 12], "attention_mask": mask}

    with pytest.raises(ValueError, match="attention_mask shape .* does not match input_ids shape"):
        _prepare([row])


def test_transposed_rank_two_mask_does_not_relabel_calibration_tokens():
    ids = [[10, 11, 12], [20, 21, 22]]
    valid = [[1, 0, 1], [0, 1, 1]]
    transposed = list(map(list, zip(*valid)))
    good = _prepare([{"input_ids": ids, "attention_mask": valid}])
    assert [batch["input_ids"][batch["attention_mask"]].tolist() for batch in good] == [[10, 12], [21, 22]]

    with pytest.raises(ValueError, match="attention_mask shape .* does not match input_ids shape"):
        _prepare([{"input_ids": ids, "attention_mask": transposed}])
