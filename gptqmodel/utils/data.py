# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import random
from collections.abc import Mapping, Sized
from functools import partial
from typing import Callable, Dict, List, Optional

import torch
from torch import LongTensor, Tensor
from torch.utils.data import DataLoader

from ..models.ports.runtime import PreTrainedTokenizer


def make_data_block(
    samples: Dict[str, List[str]],
    prompt_col_name: str,
    label_col_name: str,
    tokenizer: PreTrainedTokenizer,
    preprocess_fn: Optional[Callable] = None,
    sample_max_len: int = 1024,
    block_max_len: int = 2048,
    add_eos_token: bool = False,
    truncate_prompt: bool = True,
    merge_prompt_label: bool = False,
) -> Dict[str, List[LongTensor]]:
    """A simple implementation of text generation oriented smart batching to maximize VRAM usage when evaluation

    :param samples: Dict[str, List[str]], samples that used to make data blocks
    :param prompt_col_name: str, name of the key in samples whose value stores prompt
    :param label_col_name: str, name of the key in samples whose value stores label
    :param tokenizer: transformers.PretrainedTokenizer, tokenizer that used to tokenize samples
    :param preprocess_fn: Optional[Callable], optional function that used to preprocess samples such as
        refactor the data structure of samples, note the output of this function must be a dict whose keys
        at least contains `prompt_col_name` and `label_col_name`
    :param sample_max_len: int, defaults to 1024, max tokens number of each sample (before padding)
    :param block_max_len: int, defaults to 2048, max tokens number of each data block (after padding)
    :param add_eos_token: bool, defaults to False, whether add eos_token or not to the label
    :param truncate_prompt: bool, defaults to True, whether to truncate prompt if the sample's total tokens
        number exceeds `sample_max_len`, if not, will truncate label and drop this sample when all tokens
        in label are truncated. When the label alone is longer than `sample_max_len`, the label is capped
        to `sample_max_len` and the prompt is dropped, so the sample length is always enforced
    :param merge_prompt_label: bool, defaults to False, will merge label into prompt if set to True, usually
        this only required when doing language modeling task
    :return: Dict[str, List[torch.LongTensor]], a dict whose keys are `input_ids`, `attention_mask` and
        `label` and values are a list of torch.LongTensor

    Raises `ValueError` when a sample is longer than `block_max_len`, since such
    a sample cannot be placed in any block.
    """
    if preprocess_fn:
        samples = preprocess_fn(samples)

    prompts = samples[prompt_col_name]
    labels = samples[label_col_name]

    # tokenize samples
    tokenized_prompts = tokenizer(prompts, truncation=False)["input_ids"]
    tokenized_labels = tokenizer(labels, truncation=False)["input_ids"]

    # filter tokenized samples by length
    for idx, (tokenized_prompt, tokenized_label) in enumerate(zip(tokenized_prompts, tokenized_labels)):
        if add_eos_token:
            tokenized_label += [tokenizer.eos_token_id]
        len_prompt = len(tokenized_prompt)
        len_label = len(tokenized_label)
        if len_prompt + len_label > sample_max_len:
            if truncate_prompt:
                # The label cannot borrow more room than the whole sample
                # budget. Cap it first, then keep the tail of the prompt that
                # still fits, so the sample never exceeds sample_max_len even
                # when the label alone is longer than the budget.
                if len_label > sample_max_len:
                    tokenized_label = tokenized_label[:sample_max_len]
                    len_label = sample_max_len
                keep_prompt = max(0, sample_max_len - len_label)
                if len_prompt > keep_prompt:
                    tokenized_prompt = tokenized_prompt[len_prompt - keep_prompt :]
            else:
                keep_label = max(0, sample_max_len - len_prompt)
                tokenized_label = tokenized_label[:keep_label]
        tokenized_prompts[idx] = tokenized_prompt
        tokenized_labels[idx] = tokenized_label

    # make data blocks of samples
    # A rejected sample has an empty label after truncation; filtering on that
    # directly keeps the pass linear (#7809).
    tokenized_samples = sorted(
        [(p, l) for p, l in zip(tokenized_prompts, tokenized_labels) if l],
        key=lambda x: (len(x[0]) + len(x[1])) if merge_prompt_label else len(x[0]),
    )
    sample_blocks = []
    sample_block = []
    blk_max_len = 0
    blk_total_len = 0
    for tokenized_sample in tokenized_samples:
        prompt_ids, label_ids = tokenized_sample
        ori_sample_len = len(prompt_ids)
        if merge_prompt_label:
            ori_sample_len += len(label_ids)
        if ori_sample_len > block_max_len:
            raise ValueError(
                f"sample length {ori_sample_len} exceeds block_max_len={block_max_len}; "
                "raise block_max_len or lower sample_max_len"
            )
        if ori_sample_len <= blk_max_len:
            additional_len = blk_max_len
            sample_len = blk_max_len
        else:
            additional_len = len(sample_block) * (ori_sample_len - blk_max_len) + ori_sample_len
            sample_len = ori_sample_len

        if blk_total_len + additional_len > block_max_len:
            # Never append an empty block: ``max()`` on it later would raise.
            if sample_block:
                sample_blocks.append((copy.copy(sample_block), blk_max_len))
            sample_block = []
            blk_max_len = 0
            blk_total_len = 0
            sample_len = ori_sample_len
            additional_len = ori_sample_len

        sample_block.append(tokenized_sample)
        blk_max_len = max(blk_max_len, sample_len)
        blk_total_len += additional_len

    if sample_block:
        sample_blocks.append((copy.copy(sample_block), blk_max_len))
    del sample_block
    del blk_max_len
    del blk_total_len

    new_samples = {"input_ids": [], "attention_mask": [], "labels": []}
    # padding each data block internally
    for block, blk_max_len in sample_blocks:
        input_ids = []
        attention_mask = []
        label_ids = []
        label_max_len = max([len(sample[1]) for sample in block])

        for sample in block:
            tokenized_prompt, tokenized_label = sample
            sample_len = len(tokenized_prompt)
            if merge_prompt_label:
                sample_len += len(tokenized_label)
            pad_num = blk_max_len - sample_len
            if merge_prompt_label:
                input_ids.append([tokenizer.pad_token_id] * pad_num + tokenized_prompt + tokenized_label)
                label_ids.append([-100] * (pad_num + len(tokenized_prompt)) + tokenized_label)
            else:
                input_ids.append([tokenizer.pad_token_id] * pad_num + tokenized_prompt)
                label_ids.append([-100] * (label_max_len - len(tokenized_label)) + tokenized_label)
            attention_mask.append([0] * pad_num + [1] * sample_len)

        new_samples["input_ids"].append(input_ids)
        new_samples["attention_mask"].append(attention_mask)
        new_samples["labels"].append(label_ids)

    return new_samples

def collate_data(
    batch: List[Dict[str, List[List[int]]]],
    pad_token_id: int,
    padding_side: str = "right",
) -> Dict[str, Tensor]:
    """
    Collate an outer batch (size B) of items, where each item holds multiple rows.
    We flatten the rows across items, pad to a global max length, and stack into
    [total_rows, max_len] tensors for HF Transformers.

    Each element of `batch` looks like:
      {
        "input_ids": List[List[int]],       # rows
        "attention_mask": List[List[int]],  # rows (0/1 ints, cast to bool here)
      }
    """
    # Flatten rows across all items in the outer batch
    rows_ids = []
    rows_mask = []
    rows_labels = []
    has_labels = any("labels" in item for item in batch)

    for item in batch:
        ids_list = item["input_ids"]
        msk_list = item["attention_mask"]
        lbl_list = item.get("labels") if has_labels else None

        # sanity check shapes per row
        assert len(ids_list) == len(msk_list), "input_ids and attention_mask row counts must match"
        # A tensor-backed label column has no usable truth value, so test for
        # absence explicitly (#7888).
        if has_labels and (lbl_list is None or len(lbl_list) != len(ids_list)):
            raise ValueError("input_ids and labels row counts must match")

        for r in range(len(ids_list)):
            ids = torch.as_tensor(ids_list[r], dtype=torch.long)
            # make mask boolean immediately
            msk = torch.as_tensor(msk_list[r], dtype=torch.bool)

            if ids.numel() != msk.numel():
                raise ValueError("Row has mismatched lengths between input_ids and attention_mask")

            rows_ids.append(ids)
            rows_mask.append(msk)
            if has_labels:
                rows_labels.append(torch.as_tensor(lbl_list[r], dtype=torch.long))

    # Compute global max length
    max_len = max(t.numel() for t in rows_ids) if rows_ids else 0

    # Right- or left-pad each row to global max_len
    def right_pad(row: torch.Tensor, pad_value, dtype=None) -> torch.Tensor:
        pad_len = max_len - row.numel()
        if pad_len <= 0:
            return row
        return torch.cat(
            [
                row,
                torch.full((pad_len,), pad_value, dtype=dtype or row.dtype, device=row.device),
            ],
            dim=0,
        )

    def left_pad(row: torch.Tensor, pad_value, dtype=None) -> torch.Tensor:
        pad_len = max_len - row.numel()
        if pad_len <= 0:
            return row
        return torch.cat(
            [
                torch.full((pad_len,), pad_value, dtype=dtype or row.dtype, device=row.device),
                row,
            ],
            dim=0,
        )

    if padding_side == "left":
        pad_fn = left_pad
    elif padding_side == "right":
        pad_fn = right_pad
    else:
        raise ValueError(f"Unsupported padding_side `{padding_side}`. Expected `left` or `right`.")

    padded_ids = [pad_fn(t, pad_token_id, dtype=torch.long) for t in rows_ids]
    # pad masks with False, not 0
    padded_msk = [pad_fn(t, False, dtype=torch.bool) for t in rows_mask]

    # Stack into [total_rows_in_batch, max_len]
    input_ids = torch.stack(padded_ids, dim=0) if padded_ids else torch.empty((0, 0), dtype=torch.long)
    attention_mask = torch.stack(padded_msk, dim=0) if padded_msk else torch.empty((0, 0), dtype=torch.bool)

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if has_labels:
        # Labels carry their own length: an unmerged prompt's label is shorter
        # than the row, so pad to the label maximum, not the row maximum (#7808).
        # Pad on the same side as the inputs so a causal target stays aligned
        # with its prediction position (#7887), on the label's own device so an
        # accelerator batch does not round-trip through the host (#7889).
        max_label_len = max(t.numel() for t in rows_labels) if rows_labels else 0

        def pad_label(label: torch.Tensor) -> torch.Tensor:
            pad_len = max_label_len - label.numel()
            if pad_len <= 0:
                return label
            fill = torch.full((pad_len,), -100, dtype=label.dtype, device=label.device)
            return torch.cat((fill, label) if padding_side == "left" else (label, fill), dim=0)

        padded_labels = [pad_label(t) for t in rows_labels]
        result["labels"] = (
            torch.stack(padded_labels, dim=0) if padded_labels else torch.empty((0, 0), dtype=torch.long)
        )
    return result


def get_dataloader(
    data_path_or_name: str,
    prompt_col_name: str,
    label_col_name: str,
    tokenizer: PreTrainedTokenizer,
    load_fn: Optional[Callable] = None,
    preprocess_fn: Optional[Callable] = None,
    num_samples: int = 128,
    sample_max_len: int = 1024,
    block_max_len: int = 2048,
    add_eos_token: bool = False,
    truncate_prompt: bool = True,
    merge_prompt_label: bool = False,
    load_fn_kwargs: Optional[dict] = None,
    preprocess_fn_kwargs: Optional[dict] = None,
    **kwargs,
) -> DataLoader:
    """load dataset and build dataloader

    :param data_path_or_name: str, dataset name in hf-hub or local file path
    :param prompt_col_name: str, see `make_data_block`
    :param label_col_name: str, see `make_data_block`
    :param tokenizer: str, see `make_data_block`
    :param load_fn: Optional[Callable], defaults to None, function used to load dataset, if not specified,
        use `gptqmodel.utils.dataset_loader.load_dataset`
    :param preprocess_fn: Optional[Callable], see `make_data_block`
    :param num_samples: int, defaults to 128, total samples used to evaluation
    :param sample_max_len: int, see `make_data_block`
    :param block_max_len: int, see `make_data_block`
    :param add_eos_token: bool, see `make_data_block`
    :param truncate_prompt: bool, see `make_data_block`
    :param merge_prompt_label: bool, see `make_data_block`
    :param load_fn_kwargs: Optional[dict], defaults to None, keyword arguments used
        for `load_fn` or `gptqmodel.utils.dataset_loader.load_dataset`
    :param preprocess_fn_kwargs: Optional[dict], defaults to None, keyword arguments used
        for `preprocess_fn`
    :param kwargs: additional keyword arguments will be passed to torch's `DataLoader` initialization,
        note values of `batch_size`, `shuffle` and `collate_fn` will always be overridden to fixed value
    :return: torch.utils.data.DataLoader

    Streaming datasets (``IterableDataset``/``IterableDatasetDict``) are not
    supported because the sampling and packing pipeline needs random access and
    a known length; materialize the split before calling this helper.
    """

    from gptqmodel.utils.dataset_loader import load_dataset

    if not load_fn_kwargs:
        load_fn_kwargs = {}
    if not preprocess_fn_kwargs:
        preprocess_fn_kwargs = {}

    if load_fn:
        ds = load_fn(data_path_or_name, **load_fn_kwargs)
    else:
        ds = load_dataset(data_path_or_name, **load_fn_kwargs)

    if isinstance(ds, Mapping):
        if "evaluation" in ds:
            ds = ds["evaluation"]
        elif "test" in ds:
            ds = ds["test"]
        else:
            ds = ds["train"]

    if not isinstance(ds, Sized):
        raise TypeError(
            "get_dataloader does not support streaming/IterableDataset inputs "
            f"(got {type(ds).__name__}); materialize the split first, for example "
            "with `Dataset.from_list(list(ds))`"
        )

    preprocess = (
        partial(preprocess_fn, **preprocess_fn_kwargs)
        if callable(preprocess_fn)
        else None
    )
    ds = ds.select(
        indices=random.sample(range(len(ds)), min(len(ds), num_samples)),
        keep_in_memory=True,
    )
    ds = ds.map(
        make_data_block,
        batched=True,
        batch_size=len(ds),
        num_proc=1,
        remove_columns=ds.column_names,
        keep_in_memory=True,
        load_from_cache_file=False,
        fn_kwargs={
            "prompt_col_name": prompt_col_name,
            "label_col_name": label_col_name,
            "tokenizer": tokenizer,
            "preprocess_fn": preprocess,
            "sample_max_len": sample_max_len,
            "block_max_len": block_max_len,
            "add_eos_token": add_eos_token,
            "truncate_prompt": truncate_prompt,
            "merge_prompt_label": merge_prompt_label,
        },
    )

    # override some arguments' values in kwargs despite user specified
    kwargs["batch_size"] = 1
    kwargs["shuffle"] = False
    kwargs["collate_fn"] = partial(collate_data, pad_token_id=tokenizer.pad_token_id)
    dl = DataLoader(ds, **kwargs)

    return dl
