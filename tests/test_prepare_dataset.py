# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models.base import BaseQModel
from gptqmodel.quantization import METHOD, CalibrationConfig
from gptqmodel.utils.calibration import batched_conversations, normalize_chat_calibration_sample
from gptqmodel.utils.data import collate_data


class _StubTokenizer:
    pad_token_id = 0

    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        if isinstance(text, list):
            raise ValueError("_StubTokenizer only supports string inputs")
        token_ids = [self._encode_char(ch) for ch in str(text)]
        attn = [1] * len(token_ids)
        input_tensor = torch.tensor([token_ids], dtype=torch.long)
        mask_tensor = torch.tensor([attn], dtype=torch.long)
        return {"input_ids": input_tensor, "attention_mask": mask_tensor}

    @staticmethod
    def _encode_char(ch: str) -> int:
        value = ord(ch)
        return value if value > 0 else 1


class _CausalMaskTokenizer(_StubTokenizer):
    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        tokenized = super().__call__(text, return_tensors=return_tensors, add_special_tokens=add_special_tokens)
        seq = tokenized["input_ids"].shape[1]
        causal_mask = torch.tril(torch.ones((1, 1, seq, seq), dtype=torch.long))
        tokenized["attention_mask"] = causal_mask
        return tokenized


class _ChatStubTokenizer(_StubTokenizer):
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        # Mirror the HF chat-template path closely enough to verify precedence.
        assert tokenize is False
        rendered = "".join(f"<{item['role']}>{item['content']}" for item in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered


class _MissingChatTemplateTokenizer(_StubTokenizer):
    chat_template = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        raise AssertionError("apply_chat_template should not be used when no chat template is configured")


class _RaisingGetChatTemplateTokenizer(_StubTokenizer):
    chat_template = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        raise AssertionError("apply_chat_template should not be used when get_chat_template raises")

    def get_chat_template(self, chat_template=None, tools=None):
        raise ValueError("tokenizer.chat_template is not set")


def _make_qmodel() -> BaseQModel:
    model = BaseQModel.__new__(BaseQModel)
    model.tokenizer = _StubTokenizer()
    model.support_batch_quantize = True
    dummy_config = type("_Cfg", (), {"max_position_embeddings": 128})()
    dummy_model = type("_DummyModel", (), {"config": dummy_config})()
    model.model = dummy_model
    return model


def _make_qmodel_with_tokenizer(tokenizer) -> BaseQModel:
    model = _make_qmodel()
    model.tokenizer = tokenizer
    return model


def _sample_dataset():
    return [
        {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]},
        {"input_ids": [[3]], "attention_mask": [[1]]},
    ]


def test_normalize_chat_calibration_sample_supports_public_text_inputs():
    expected = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "hello"}],
        }
    ]

    assert normalize_chat_calibration_sample("hello") == expected
    assert normalize_chat_calibration_sample({"text": "hello", "source": "dataset"}) == expected


def test_normalize_chat_calibration_sample_unwraps_messages_and_preserves_conversations():
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "image.jpg"},
                {"type": "text", "text": "describe it"},
            ],
        }
    ]

    assert normalize_chat_calibration_sample({"messages": conversation}) is conversation
    assert normalize_chat_calibration_sample(conversation) is conversation


def test_batched_conversations_normalizes_before_model_preprocessing():
    processed = []

    def preprocess(sample):
        processed.append(sample)
        return sample

    batches = list(
        batched_conversations(
            ["first", {"text": "second"}],
            batch_size=2,
            process_func=preprocess,
        )
    )

    assert batches == [processed]
    assert [sample[0]["content"][0]["text"] for sample in processed] == ["first", "second"]


def test_prepare_dataset_concat_without_separator():
    qmodel = _make_qmodel()
    dataset = copy.deepcopy(_sample_dataset())

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_concat_size=5,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
        calibration_concat_separator=None,
    )

    assert len(batches) == 1
    input_ids = batches[0]["input_ids"].tolist()
    attention_mask = batches[0]["attention_mask"].int().tolist()

    assert input_ids == [[1, 2, 3, 0, 0]]
    assert attention_mask == [[1, 1, 1, 0, 0]]


def test_prepare_dataset_concat_with_separator():
    qmodel = _make_qmodel()
    dataset = copy.deepcopy(_sample_dataset())

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_concat_size=5,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
        calibration_concat_separator="##",
    )

    assert len(batches) == 1
    input_ids = batches[0]["input_ids"].tolist()
    attention_mask = batches[0]["attention_mask"].int().tolist()

    sep_tokens = [_StubTokenizer._encode_char("#"), _StubTokenizer._encode_char("#")]
    assert input_ids == [[1, 2, *sep_tokens, 3]]
    assert attention_mask == [[1, 1, 1, 1, 1]]


def test_prepare_dataset_splits_long_row_across_blocks():
    qmodel = _make_qmodel()
    long_row = {"input_ids": [[1, 2, 3, 4, 5, 6]], "attention_mask": [[1, 1, 1, 1, 1, 1]]}
    dataset = [long_row]

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_concat_size=5,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
        calibration_concat_separator=None,
    )

    assert len(batches) == 2
    first_ids = batches[0]["input_ids"].tolist()
    second_ids = batches[1]["input_ids"].tolist()
    first_mask = batches[0]["attention_mask"].int().tolist()
    second_mask = batches[1]["attention_mask"].int().tolist()
    assert first_ids == [[1, 2, 3, 4, 5]]
    assert first_mask == [[1, 1, 1, 1, 1]]
    assert second_ids == [[6, 0, 0, 0, 0]]
    assert second_mask == [[1, 0, 0, 0, 0]]


def test_prepare_dataset_concat_preserves_every_row_of_a_2d_item():
    """Concatenation must not drop rows after the first of a 2-D item."""

    qmodel = _make_qmodel()
    dataset = [
        {
            "input_ids": [[11, 12, 13], [21, 22, 23]],
            "attention_mask": [[1, 1, 1], [1, 0, 1]],
        }
    ]
    common = {
        "calibration_dataset_sort": None,
        "batch_size": 1,
        "calibration_data_min_length": 0,
        "calibration_concat_separator": None,
    }

    non_concat = qmodel.prepare_dataset(
        calibration_dataset=copy.deepcopy(dataset),
        calibration_dataset_concat_size=None,
        **common,
    )
    concat = qmodel.prepare_dataset(
        calibration_dataset=copy.deepcopy(dataset),
        calibration_dataset_concat_size=4,
        **common,
    )

    non_concat_tokens = sum(int(batch["attention_mask"].sum()) for batch in non_concat)
    concat_tokens = sum(int(batch["attention_mask"].sum()) for batch in concat)
    assert non_concat_tokens == 5
    assert concat_tokens == non_concat_tokens

    ids = [int(value) for batch in concat for value in batch["input_ids"][0].tolist()]
    masks = [int(value) for batch in concat for value in batch["attention_mask"][0].tolist()]
    # Both rows are present in order; the masked position is stripped instead
    # of being packed, and only trailing padding follows (#4311).
    assert ids == [11, 12, 13, 21, 23, 0, 0, 0]
    assert masks == [1, 1, 1, 1, 1, 0, 0, 0]


def test_prepare_dataset_concat_separates_rows_of_a_2d_item():
    qmodel = _make_qmodel()
    dataset = [{"input_ids": [[1, 2], [3, 4]], "attention_mask": [[1, 1], [1, 1]]}]

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_concat_size=10,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
        calibration_concat_separator="##",
    )

    sep_tokens = [_StubTokenizer._encode_char("#"), _StubTokenizer._encode_char("#")]
    assert len(batches) == 1
    assert batches[0]["input_ids"].tolist() == [[1, 2, *sep_tokens, 3, 4, 0, 0, 0, 0]]
    assert batches[0]["attention_mask"].int().tolist() == [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]]


def test_prepare_dataset_collapses_causal_attention_mask():
    qmodel = _make_qmodel_with_tokenizer(_CausalMaskTokenizer())

    batches = qmodel.prepare_dataset(
        calibration_dataset=["abc"],
        calibration_dataset_concat_size=None,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
        calibration_concat_separator=None,
    )

    assert len(batches) == 1
    assert batches[0]["input_ids"].tolist() == [[97, 98, 99]]
    assert batches[0]["attention_mask"].int().tolist() == [[1, 1, 1]]


def test_quantize_with_calibration_honors_calibration_min_length(monkeypatch):
    from gptqmodel.looper import gptq_processor, module_looper

    qmodel = _make_qmodel()
    qmodel.quantize_config = SimpleNamespace(
        adapter=None,
        method=METHOD.GPTQ,
        preprocessors=None,
        gc_mode=None,
        activation_mode=None,
        offload=OffloadConfig(enabled=False),
        fallback=None,
    )
    prepared_datasets = []

    class _StubProcessor:
        def __init__(self, **kwargs):
            calibration = kwargs["calibration"]
            self.calibration_dataset = calibration.prepare_dataset(
                calibration_dataset=calibration.dataset,
                calibration_dataset_concat_size=calibration.concat_size,
                calibration_dataset_sort=calibration.sort,
                batch_size=calibration.batch_size,
                calibration_data_min_length=calibration.min_length,
                calibration_concat_separator=calibration.concat_separator,
            )
            prepared_datasets.append(self.calibration_dataset)

    class _StubModuleLooper:
        def __init__(self, _model, *, processors, **_kwargs):
            self.processors = processors
            self.layer_module_coverage = SimpleNamespace(report=lambda *_args: None)

        def loop(self, **_kwargs):
            return self.processors[0].calibration_dataset

    monkeypatch.setattr(gptq_processor, "GPTQProcessor", _StubProcessor)
    monkeypatch.setattr(module_looper, "ModuleLooper", _StubModuleLooper)

    result = qmodel._quantize_with_calibration(
        calibration=CalibrationConfig(dataset=["short"], sort=None, min_length=1),
        backend=None,
        embed_quant_config=None,
    )

    assert result is prepared_datasets[0]
    assert len(result) == 1
    assert result[0]["input_ids"].tolist() == [[ord(char) for char in "short"]]
    assert qmodel.prepare_dataset(calibration_dataset=["short"]) == []


def test_calibrated_preprocessor_factory_omits_primary_only_arguments(monkeypatch):
    from gptqmodel.looper import module_looper
    from gptqmodel.models.quantization_run_plan import ProcessorStep

    qmodel = _make_qmodel()
    qmodel.quantize_config = SimpleNamespace(
        adapter=None,
        method=METHOD.GPTQ,
        preprocessors=[object()],
        gc_mode=None,
        activation_mode=None,
        offload=OffloadConfig(enabled=False),
        fallback=None,
    )
    constructed = []

    class _StubPreprocessor:
        def __init__(self, **kwargs):
            assert "calculate_w_wq_diff" not in kwargs
            calibration = kwargs["calibration"]
            assert calibration.dataset is None
            assert calibration.prepare_dataset is None
            constructed.append(self)

    class _StubPrimary:
        def __init__(self, **kwargs):
            calibration = kwargs["calibration"]
            self.calibration_dataset = calibration.prepare_dataset(
                calibration_dataset=calibration.dataset,
                calibration_dataset_concat_size=calibration.concat_size,
                calibration_dataset_sort=calibration.sort,
                batch_size=calibration.batch_size,
                calibration_data_min_length=calibration.min_length,
                calibration_concat_separator=calibration.concat_separator,
            )
            constructed.append(self)

    class _StubModuleLooper:
        def __init__(self, _model, *, processors, **_kwargs):
            self.processors = processors
            self.layer_module_coverage = SimpleNamespace(report=lambda *_args: None)

        def loop(self, **_kwargs):
            return self.processors[-1].calibration_dataset

    monkeypatch.setattr(
        "gptqmodel.models.base.processor_class",
        lambda step: _StubPreprocessor if step is ProcessorStep.PREPROCESSOR else _StubPrimary,
    )
    monkeypatch.setattr(module_looper, "ModuleLooper", _StubModuleLooper)

    result = qmodel._quantize_with_calibration(
        calibration=CalibrationConfig(dataset=["short"], sort=None, min_length=1),
        backend=None,
        embed_quant_config=None,
        run_plan=SimpleNamespace(
            weight_only=False,
            processors=(ProcessorStep.PREPROCESSOR, ProcessorStep.GPTQ),
            batch_size=1,
            loop_backend=None,
        ),
    )

    assert len(constructed) == 2
    assert result[0]["input_ids"].tolist() == [[ord(char) for char in "short"]]


def test_prepare_dataset_normalizes_rank_4_attention_mask():
    qmodel = _make_qmodel()
    keep = torch.tensor([True, True, True, False, False], dtype=torch.bool)
    seq_len = keep.numel()
    causal = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.bool)
    for query_idx in range(seq_len):
        causal[0, 0, query_idx] = keep & (torch.arange(seq_len) <= query_idx)

    dataset = [{"input_ids": [[1, 2, 3, 0, 0]], "attention_mask": causal}]

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
    )

    assert len(batches) == 1
    # The rank-4 mask collapses to the 2-D keep mask, and the trailing mask-0
    # positions are tokenizer padding, stripped since #4889.
    assert batches[0]["input_ids"].tolist() == [[1, 2, 3]]
    assert batches[0]["attention_mask"].int().tolist() == [[1, 1, 1]]


def test_prepare_dataset_prefers_apply_chat_template_for_messages():
    qmodel = _make_qmodel()
    qmodel.tokenizer = _ChatStubTokenizer()
    dataset = [
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ],
            "text": "raw-fallback",
        }
    ]

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
    )

    templated = qmodel.tokenizer.apply_chat_template(dataset[0]["messages"], tokenize=False, add_generation_prompt=False)
    expected_ids = qmodel.tokenizer(templated, return_tensors="pt")["input_ids"].tolist()
    raw_text_ids = qmodel.tokenizer(dataset[0]["text"], return_tensors="pt")["input_ids"].tolist()

    assert batches[0]["input_ids"].tolist() == expected_ids
    assert batches[0]["input_ids"].tolist() != raw_text_ids


def test_prepare_dataset_falls_back_to_text_when_chat_template_is_missing():
    qmodel = _make_qmodel()
    qmodel.tokenizer = _MissingChatTemplateTokenizer()
    dataset = [
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ],
            "text": "raw-fallback",
        }
    ]

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
    )

    expected_ids = qmodel.tokenizer(dataset[0]["text"], return_tensors="pt")["input_ids"].tolist()
    assert batches[0]["input_ids"].tolist() == expected_ids


def test_prepare_dataset_falls_back_to_text_when_get_chat_template_raises():
    qmodel = _make_qmodel()
    qmodel.tokenizer = _RaisingGetChatTemplateTokenizer()
    dataset = [
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ],
            "text": "raw-fallback",
        }
    ]

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
    )

    expected_ids = qmodel.tokenizer(dataset[0]["text"], return_tensors="pt")["input_ids"].tolist()
    assert batches[0]["input_ids"].tolist() == expected_ids


def test_collate_data_uses_right_padding_by_default():
    batch = [
        {
            "input_ids": [[1, 2, 3], [4, 5]],
            "attention_mask": [[1, 1, 1], [1, 1]],
        },
    ]

    result = collate_data(batch, pad_token_id=0)

    assert result["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert result["attention_mask"].int().tolist() == [[1, 1, 1], [1, 1, 0]]


def test_collate_data_left_padding_when_requested():
    batch = [
        {
            "input_ids": [[1, 2, 3], [4, 5]],
            "attention_mask": [[1, 1, 1], [1, 1]],
        },
    ]

    result = collate_data(batch, pad_token_id=0, padding_side="left")

    assert result["input_ids"].tolist() == [[1, 2, 3], [0, 4, 5]]
    assert result["attention_mask"].int().tolist() == [[1, 1, 1], [0, 1, 1]]


def test_collate_data_raises_for_invalid_padding_side():
    batch = [
        {
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]],
        }
    ]

    with pytest.raises(ValueError, match="Unsupported padding_side"):
        collate_data(batch, pad_token_id=0, padding_side="center")


def test_prepare_dataset_uses_tokenizer_padding_side_left():
    qmodel = _make_qmodel()
    qmodel.tokenizer.padding_side = "left"

    batches = qmodel.prepare_dataset(
        calibration_dataset=[[1, 2, 3, 4], [5, 6]],
        calibration_dataset_sort=None,
        batch_size=2,
        calibration_data_min_length=0,
    )

    assert batches[0]["input_ids"].tolist() == [[1, 2, 3, 4], [0, 0, 5, 6]]
    assert batches[0]["attention_mask"].int().tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]


def test_prepare_dataset_concat_respects_tokenizer_padding_side_left():
    qmodel = _make_qmodel()
    qmodel.tokenizer.padding_side = "left"
    dataset = copy.deepcopy(_sample_dataset())

    batches = qmodel.prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_concat_size=5,
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
        calibration_concat_separator=None,
    )

    assert len(batches) == 1
    assert batches[0]["input_ids"].tolist() == [[0, 0, 1, 2, 3]]
    assert batches[0]["attention_mask"].int().tolist() == [[0, 0, 1, 1, 1]]


def test_prepare_dataset_trims_left_padded_rows_from_the_left_edge():
    qmodel = _make_qmodel()
    qmodel.tokenizer.padding_side = "left"
    qmodel.model.config.max_position_embeddings = 4

    batches = qmodel.prepare_dataset(
        calibration_dataset=[{"input_ids": [[0, 0, 11, 12, 13, 14]], "attention_mask": [[0, 0, 1, 1, 1, 1]]}],
        calibration_dataset_sort=None,
        batch_size=1,
        calibration_data_min_length=0,
    )

    assert len(batches) == 1
    assert batches[0]["input_ids"].tolist() == [[11, 12, 13, 14]]
    assert batches[0]["attention_mask"].int().tolist() == [[1, 1, 1, 1]]
