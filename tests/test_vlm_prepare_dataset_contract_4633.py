# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Every VLM ``prepare_dataset`` override keeps the shared calibration contract.

#4228/#4308 gave the vision-language overrides one contract in
``models/definitions/_vlm_calibration.py``: pre-tokenized rows and columnar
mappings take the base text path, ``CalibrationConfig.concat_size`` is rejected for
conversations, and the processor path only sees chat conversations. Definitions
added afterwards copied the conversation loop and silently bypassed it, so a
documented ``[{"input_ids": ...}]`` dataset was rendered as an empty chat
prompt or calibrated on the literal text ``"input_ids"`` (issue #4633).

The parametrization discovers every exported definition that overrides
``prepare_dataset`` instead of listing models by hand, so a new definition
cannot skip the contract again.
"""

import copy
import importlib
import inspect
import pkgutil
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import gptqmodel.models.definitions as definitions
from gptqmodel.models.base import BaseQModel


# Every exported definition with its own ``prepare_dataset`` or its own
# ``conversation_calibration`` choice for the base path. Inherited
# implementations are already covered by the definitions that own them.
VLM_PREPARE_DATASET_DEFINITIONS = sorted(
    (
        cls
        for _, cls in inspect.getmembers(definitions, inspect.isclass)
        if issubclass(cls, BaseQModel)
        and ("prepare_dataset" in cls.__dict__ or "conversation_calibration" in cls.__dict__)
    ),
    key=lambda cls: (cls.__module__, cls.__name__),
)


# Headless text variants (e.g. ``qwen2_vl_text``) set ``conversation_calibration =
# False`` to opt out of the inherited conversation path (#6488). They still take
# token rows, but never reach the processor-backed conversation preparation.
CONVERSATION_PATH_DEFINITIONS = [
    cls
    for cls in VLM_PREPARE_DATASET_DEFINITIONS
    if cls.conversation_calibration or "prepare_dataset" in cls.__dict__
]

class _StubTokenizer:
    pad_token_id = 0
    padding_side = "right"
    truncation_side = "right"
    chat_template = "stub"

    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        token_ids = [ord(char) for char in str(text)] or [1]
        return {
            "input_ids": torch.tensor([token_ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
        }


class _PaddingProcessor:
    """Processor that pads like the real chat templates, or raises like them.

    ``apply_chat_template`` without padding cannot stack unequal conversation
    lengths into a tensor. Reproducing that failure keeps the ``batch_size > 1``
    regression observable instead of masking it behind a fixed-width stub.
    """

    def __init__(self):
        self.calls = []

    @staticmethod
    def _length(conversation):
        return max(1, len(str(conversation)))

    def apply_chat_template(self, conversations, **kwargs):
        self.calls.append(kwargs)
        if isinstance(conversations, dict):
            conversations = [conversations]
        lengths = [self._length(conversation) for conversation in conversations]
        padding = kwargs.get("padding")
        if padding is None:
            padding = kwargs.get("processor_kwargs", {}).get("padding")
        if not padding and len(set(lengths)) > 1:
            raise ValueError(
                "Unable to create tensor, you should probably activate truncation "
                "and/or padding with 'padding=True' and 'truncation=True'."
            )
        width = max(lengths)
        input_ids = torch.ones((len(conversations), width), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, length in enumerate(lengths):
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


def _make_model(cls):
    model = object.__new__(cls)
    nn.Module.__init__(model)
    model.tokenizer = _StubTokenizer()
    model.support_batch_quantize = True
    return model


def _fail_load_processor(self):
    raise AssertionError(
        "Pre-tokenized calibration must not load the multimodal processor"
    )


_CALLER_MASK = [1] * 20 + [0] + [1] * 24


def _conversation(text):
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def test_discovery_covers_the_models_named_in_the_issue():
    names = {cls.__name__ for cls in VLM_PREPARE_DATASET_DEFINITIONS}

    assert {
        "CohereCompassQModel",
        "HunYuanVLQModel",
        "MuseGlimmerQModel",
        "InklingMMQModel",
    } <= names


@pytest.mark.parametrize(
    "cls", VLM_PREPARE_DATASET_DEFINITIONS, ids=lambda cls: cls.__name__
)
def test_pretokenized_rows_never_reach_the_processor(cls, monkeypatch):
    monkeypatch.setattr(cls, "load_processor", _fail_load_processor, raising=False)
    model = _make_model(cls)
    rows = [
        {"input_ids": [0] + list(range(100, 140)), "attention_mask": [0] + [1] * 40},
        {"input_ids": list(range(200, 245)), "attention_mask": _CALLER_MASK},
    ]

    batches = model.prepare_dataset(rows, batch_size=1)

    assert [batch["input_ids"].tolist() for batch in batches] == [
        [list(range(100, 140))],
        [list(range(200, 245))],
    ]
    assert batches[1]["attention_mask"].tolist() == [_CALLER_MASK]


@pytest.mark.parametrize(
    "cls", VLM_PREPARE_DATASET_DEFINITIONS, ids=lambda cls: cls.__name__
)
def test_columnar_mapping_is_unpacked_not_rendered_as_key_names(cls, monkeypatch):
    monkeypatch.setattr(cls, "load_processor", _fail_load_processor, raising=False)
    model = _make_model(cls)

    batches = model.prepare_dataset(
        {
            "input_ids": [[0] + list(range(100, 140)), list(range(200, 245))],
            "attention_mask": [[0] + [1] * 40, _CALLER_MASK],
        },
        batch_size=1,
    )

    assert [batch["input_ids"].tolist() for batch in batches] == [
        [list(range(100, 140))],
        [list(range(200, 245))],
    ]
    assert batches[1]["attention_mask"].tolist() == [_CALLER_MASK]


@pytest.mark.parametrize(
    "cls", VLM_PREPARE_DATASET_DEFINITIONS, ids=lambda cls: cls.__name__
)
def test_both_edge_pads_are_stripped_and_all_pad_rows_dropped(cls, monkeypatch):
    """#4946 strips contiguous pad positions at either edge, not just the front.

    A trailing run of tokenizer pads must leave the row at its real length, an
    interior mask zero describes a caller-built mask rather than padding and
    must survive verbatim, and an all-padding row carries no statistics so it
    is dropped instead of reaching the looper as an empty sample.
    """

    monkeypatch.setattr(cls, "load_processor", _fail_load_processor, raising=False)
    model = _make_model(cls)
    trailing_pad_ids = list(range(100, 115))
    interior_ids = list(range(200, 216))
    rows = [
        {"input_ids": trailing_pad_ids + [0, 0], "attention_mask": [1] * 15 + [0, 0]},
        {"input_ids": interior_ids, "attention_mask": [1] * 8 + [0] + [1] * 7},
        {"input_ids": [0] * 12, "attention_mask": [0] * 12},
    ]

    batches = model.prepare_dataset(rows, batch_size=1)

    assert [batch["input_ids"].tolist() for batch in batches] == [
        [trailing_pad_ids],
        [interior_ids],
    ]
    assert [batch["attention_mask"].tolist() for batch in batches] == [
        [[1] * 15],
        [[1] * 8 + [0] + [1] * 7],
    ]


def test_conversation_path_selection_excludes_text_opt_outs():
    names = {cls.__name__ for cls in CONVERSATION_PATH_DEFINITIONS}

    assert {"CohereCompassQModel", "HunYuanVLQModel", "InklingMMQModel"} <= names
    assert not {"Qwen2VLTextQModel", "Qwen2_5_VLTextQModel"} & names


@pytest.mark.parametrize(
    "cls", CONVERSATION_PATH_DEFINITIONS, ids=lambda cls: cls.__name__
)
def test_conversation_path_rejects_concat_size(cls):
    model = _make_model(cls)

    with pytest.raises(ValueError, match=r"CalibrationConfig\.concat_size"):
        model.prepare_dataset(
            [_conversation("hello")],
            batch_size=1,
            calibration_dataset_concat_size=64,
        )


@pytest.mark.parametrize("container", ["mapping", "generator", "torch_dataset"])
def test_voxtral_realtime_preserves_pretokenized_and_processor_rows(container):
    model = _make_model(definitions.VoxtralRealtimeQModel)
    pretokenized = model.prepare_dataset(
        [{"input_ids": list(range(12)), "attention_mask": [1] * 12}],
        batch_size=1,
    )
    assert pretokenized[0]["input_ids"].tolist() == [list(range(12))]

    model.model = SimpleNamespace(config=SimpleNamespace(audio_length_per_tok=2))
    model.processor = SimpleNamespace(stream_pad_id=99)
    row = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.tensor([[1, 1]]),
        "input_features": torch.arange(12).reshape(1, 2, 6).float(),
    }
    if container == "mapping":
        dataset = row
    elif container == "generator":
        dataset = iter([row])
    else:
        datasets = pytest.importorskip("datasets")
        dataset = datasets.Dataset.from_dict({key: [value.tolist()] for key, value in row.items()}).with_format("torch")

    batches = model.prepare_dataset(dataset, batch_size=1)

    assert batches[0]["input_ids"].tolist() == [[1, 2, 99]]
    assert batches[0]["attention_mask"].tolist() == [[1, 1, 1]]
    torch.testing.assert_close(batches[0]["input_features"], row["input_features"])


@pytest.mark.parametrize("container", ["dataframe", "pandas", "arrow", "stream"])
def test_voxtral_realtime_keeps_token_rows(container, monkeypatch):
    cls = definitions.VoxtralRealtimeQModel
    monkeypatch.setattr(cls, "load_processor", _fail_load_processor, raising=False)
    model = _make_model(cls)
    tokens = [list(range(1, 13)), list(range(20, 34))]
    masks = [[1] * 12, [1] * 6 + [0] + [1] * 7]
    columns = {"input_ids": tokens, "attention_mask": masks}
    if container == "dataframe":
        dataset = pytest.importorskip("pandas").DataFrame(columns)
    elif container == "stream":
        from datashoal import Dataset

        rows = iter([{"input_ids": ids, "attention_mask": mask} for ids, mask in zip(tokens, masks)])
        dataset = Dataset(lambda: rows)
    else:
        dataset = pytest.importorskip("datasets").Dataset.from_dict(columns).with_format(container)

    batches = model.prepare_dataset(dataset, batch_size=1)

    assert [batch["input_ids"].tolist() for batch in batches] == [[row] for row in tokens]
    assert [batch["attention_mask"].tolist() for batch in batches] == [[row] for row in masks]


@pytest.mark.parametrize(
    "cls",
    [
        definitions.CohereCompassQModel,
        definitions.InklingMMQModel,
        definitions.Inkling2LoopQModel,
        definitions.InternS1QModel,
    ],
    ids=lambda cls: cls.__name__,
)
def test_batch_size_two_pads_unequal_conversations(cls, monkeypatch):
    processor = _PaddingProcessor()
    monkeypatch.setattr(cls, "load_processor", lambda self: processor, raising=False)
    model = _make_model(cls)

    conversations = [
        _conversation("short."),
        _conversation("a much longer calibration sample."),
    ]

    batches = model.prepare_dataset(conversations, batch_size=2)

    lengths = [len(str(row)) for row in conversations]
    expected_width = max(lengths)
    assert len(batches) == 1
    assert batches[0]["input_ids"].shape == (2, expected_width)
    assert processor.calls[0]["padding"] is True
    # Right padding: every row keeps its own tokens and the tail is masked out.
    assert batches[0]["attention_mask"].tolist() == [
        [1] * length + [0] * (expected_width - length) for length in lengths
    ]


@pytest.mark.parametrize(
    "cls",
    [definitions.UnlimitedOCRQModel, definitions.Ovis2_6_MoeQModel],
    ids=lambda cls: cls.__name__,
)
def test_processor_prepared_rows_are_ready_batches_under_the_contract(cls, monkeypatch):
    """Rows the model's own processor built pass through, but keep the contract.

    Both definitions used to return any ``input_ids`` dict list untouched, so
    ``concat_size``/``sort``/``min_length`` were ignored and text-only token
    rows skipped the base text path entirely.
    """

    monkeypatch.setattr(cls, "load_processor", _fail_load_processor, raising=False)
    model = _make_model(cls)
    rows = [
        {
            "input_ids": torch.ones((1, width), dtype=torch.long),
            "attention_mask": torch.ones((1, width), dtype=torch.long),
            "pixel_values": torch.zeros((1, 3, 4, 4)),
        }
        for width in (3, 9, 6)
    ]

    batches = model.prepare_dataset(
        rows, batch_size=1, calibration_dataset_sort="desc", calibration_data_min_length=4
    )

    assert [batch["input_ids"].shape[-1] for batch in batches] == [9, 6]
    assert all(batch["pixel_values"] is not None for batch in batches)
    with pytest.raises(ValueError, match=r"CalibrationConfig\.concat_size"):
        model.prepare_dataset(rows, batch_size=1, calibration_dataset_concat_size=64)


def test_qwen_drive_rejects_chat_conversations_clearly():
    model = _make_model(definitions.QwenDriveQModel)

    with pytest.raises(ValueError, match="chat conversations are not supported"):
        model.prepare_dataset([_conversation("hello")], batch_size=1)


def _all_definitions():
    classes = set()
    for module_info in pkgutil.iter_modules(definitions.__path__):
        module = importlib.import_module(f"{definitions.__name__}.{module_info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, BaseQModel) and cls.__module__ == module.__name__:
                classes.add(cls)
    return classes


def _definition(name):
    return next(cls for cls in _all_definitions() if cls.__name__ == name)


# Pin each shared processor call independently of the definition it exercises.
_TEMPLATE = {"tokenize": True, "add_generation_prompt": True, "return_dict": True, "return_tensors": "pt"}
_PADDING = {**_TEMPLATE, "padding": True}
_PROCESSOR_PADDING = {**_TEMPLATE, "processor_kwargs": {"padding": True}}
EXPECTED_CHAT_TEMPLATE_CALLS = {
    "Apertus1p5QModel": {**_TEMPLATE, "add_generation_prompt": False, "processor_kwargs": {"padding": True}},
    "AriaQModel": _TEMPLATE,
    "CohereCompassQModel": _PADDING,
    "DeepSeekVLQModel": _TEMPLATE,
    "DiffusionGemmaQModel": _TEMPLATE,
    "FuyuQModel": _TEMPLATE,
    "Gemma3ForConditionalGenerationGPTQ": _TEMPLATE,
    "GitQModel": _TEMPLATE,
    "GraniteDoclingQModel": _TEMPLATE,
    "HYV4VLQModel": _TEMPLATE,
    "HunYuanVLQModel": _PROCESSOR_PADDING,
    "Inkling2LoopQModel": _PADDING,
    "Inkling2QModel": _PADDING,
    "InklingMMQModel": {**_PADDING, "reasoning_effort": "medium"},
    "InternS2PreviewQModel": _PROCESSOR_PADDING,
    "InternVLQModel": _TEMPLATE,
    "LFM2VLQModel": _PADDING,
    "LFM3OmniQModel": _PADDING,
    "LFM3VLQModel": _PADDING,
    "LlavaOnevision15QModel": _TEMPLATE,
    "LlavaQModel": _PADDING,
    "LlavaQwen2QModel": _PADDING,
    "MistralLarge4QModel": _PROCESSOR_PADDING,
    "MossTranscribeDiarizeQModel": _PADDING,
    "MuseGlimmerQModel": _TEMPLATE,
    "OmniASRQModel": _PADDING,
    "SmolVLMQModel": _PADDING,
}


class _MutatingChatProcessor(_PaddingProcessor):
    """Records each call, then fills ``processor_kwargs`` in place like Transformers does."""

    def apply_chat_template(self, conversations, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if isinstance(kwargs.get("processor_kwargs"), dict):
            kwargs["processor_kwargs"].setdefault("return_tensors", "pt")
            kwargs["processor_kwargs"]["add_special_tokens"] = False
        recorded = self.calls[:]
        result = super().apply_chat_template(conversations, **kwargs)
        self.calls = recorded
        return result


def test_every_base_chat_template_definition_is_pinned():
    """A definition on the shared chat-template path must be listed above."""

    base_template = BaseQModel.prepare_inputs_for_conversations.__func__
    on_base_path = {
        cls.__name__
        for cls in _all_definitions()
        if cls.conversation_calibration and cls.prepare_inputs_for_conversations.__func__ is base_template
    }

    assert on_base_path == set(EXPECTED_CHAT_TEMPLATE_CALLS)


@pytest.mark.parametrize("name", sorted(EXPECTED_CHAT_TEMPLATE_CALLS))
def test_chat_template_kwargs_reproduce_the_replaced_calls(name, monkeypatch):
    cls = _definition(name)
    declared = copy.deepcopy(dict(cls.chat_template_kwargs))
    processor = _MutatingChatProcessor()
    monkeypatch.setattr(cls, "load_processor", lambda self: processor, raising=False)
    model = _make_model(cls)
    conversations = [_conversation("same width"), _conversation("same width")]

    # Two runs: a processor that fills nested kwargs in place must not leak
    # into the class-level declaration and change the second run.
    for _ in range(2):
        batches = model.prepare_dataset(conversations, batch_size=2)
        assert len(batches) == 1

    assert processor.calls == [EXPECTED_CHAT_TEMPLATE_CALLS[name]] * 2
    assert dict(cls.chat_template_kwargs) == declared


class _ShortBatchProcessor:
    """Returns one 4-token batch per call, below the text path's default minimum."""

    def apply_chat_template(self, conversations, **kwargs):
        return {
            "input_ids": torch.ones((len(conversations), 4), dtype=torch.long),
            "attention_mask": torch.ones((len(conversations), 4), dtype=torch.long),
        }


@pytest.mark.parametrize("name", sorted(EXPECTED_CHAT_TEMPLATE_CALLS))
def test_conversation_min_length_applies_only_when_requested(name, monkeypatch):
    """Unset `min_length` keeps short conversation batches, as the per-model overrides did."""

    cls = _definition(name)
    processor = _ShortBatchProcessor()
    monkeypatch.setattr(cls, "load_processor", lambda self: processor, raising=False)
    model = _make_model(cls)
    rows = [_conversation("short")]

    assert len(model.prepare_dataset(rows, batch_size=1)) == 1
    assert len(model.prepare_dataset(rows, batch_size=1, calibration_data_min_length=10)) == 0
    assert len(model.prepare_dataset(rows, batch_size=1, calibration_data_min_length=3)) == 1
