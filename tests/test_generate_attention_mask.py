# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.base import BaseQModel


class _RecorderModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.last_kwargs = None

    def generate(self, *args, **kwargs):
        self.last_kwargs = kwargs
        return kwargs["attention_mask"]


def test_base_qmodel_generate_normalizes_causal_attention_mask():
    qmodel = BaseQModel.__new__(BaseQModel)
    qmodel.model = _RecorderModel()
    qmodel.tokenizer = None

    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    attention_mask = torch.tril(torch.ones((1, 1, 3, 3), dtype=torch.long))

    normalized = qmodel.generate(input_ids=input_ids, attention_mask=attention_mask)

    assert normalized.shape == (1, 3)
    assert normalized.dtype is torch.bool
    assert normalized.tolist() == [[True, True, True]]
    assert qmodel.model.last_kwargs["attention_mask"].shape == (1, 3)


def test_base_qmodel_generate_uses_instance_runtime_for_string_prompts():
    qmodel = BaseQModel.__new__(BaseQModel)
    qmodel.model = object()
    qmodel.tokenizer = None

    captured = {}

    def _runtime_generate(model, **kwargs):
        captured["model"] = model
        captured["kwargs"] = kwargs
        return "runtime-output"

    qmodel._runtime_generate = _runtime_generate

    output = qmodel.generate("hello", temperature=0.3)

    assert output == "runtime-output"
    assert captured["model"] is qmodel.model
    assert captured["kwargs"]["prompts"] == "hello"
    assert captured["kwargs"]["temperature"] == 0.3


def test_base_qmodel_generate_normalizes_attention_mask_for_instance_runtime():
    qmodel = BaseQModel.__new__(BaseQModel)
    qmodel.model = object()
    qmodel.tokenizer = None

    captured = {}

    def _runtime_generate(model, **kwargs):
        captured["model"] = model
        captured["kwargs"] = kwargs
        return kwargs["attention_mask"]

    qmodel._runtime_generate = _runtime_generate

    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    attention_mask = torch.tril(torch.ones((1, 1, 3, 3), dtype=torch.long))

    normalized = qmodel.generate(input_ids=input_ids, attention_mask=attention_mask)

    assert normalized.shape == (1, 3)
    assert normalized.dtype is torch.bool
    assert normalized.tolist() == [[True, True, True]]
    assert captured["model"] is qmodel.model
    assert captured["kwargs"]["input_ids"] is input_ids
    assert captured["kwargs"]["attention_mask"].shape == (1, 3)


class _PromptTokenizer:
    pad_token_id = 0

    def __call__(self, text, return_tensors=None, padding=None, padding_side=None):
        from gptqmodel.models.ports.runtime import BatchEncoding

        return BatchEncoding(
            {"input_ids": torch.tensor([[5, 6, 7]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)}
        )


class _DiskOffloadedRecorder(torch.nn.Module):
    """A whole-model ``disk>`` load: every parameter is a meta placeholder."""

    def __init__(self, execution_device):
        super().__init__()
        from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module

        self.embed = torch.nn.Embedding(8, 4, device="meta")
        add_hook_to_module(
            self.embed,
            AlignDevicesHook(execution_device=execution_device, offload=True, weights_map={"weight": torch.zeros(8, 4)}),
        )
        self.last_kwargs = None

    @property
    def device(self):
        return next(self.parameters()).device

    def get_input_embeddings(self):
        return self.embed

    def generate(self, *args, **kwargs):
        self.last_kwargs = kwargs
        return kwargs["input_ids"]


def test_base_qmodel_generate_moves_text_prompt_to_offload_execution_device():
    # `model.device` is `meta` for a whole-model disk offload; the tokenized
    # prompt used to follow it and Transformers then failed on meta tensors.
    qmodel = BaseQModel.__new__(BaseQModel)
    torch.nn.Module.__init__(qmodel)
    qmodel.model = _DiskOffloadedRecorder(execution_device="cpu")
    qmodel.tokenizer = _PromptTokenizer()
    assert qmodel.model.device.type == "meta"

    qmodel.generate("hello", max_new_tokens=1)

    assert qmodel.model.last_kwargs["input_ids"].device == torch.device("cpu")
    assert qmodel.model.last_kwargs["attention_mask"].device == torch.device("cpu")


def test_base_qmodel_generate_keeps_text_prompt_on_resident_model_device():
    qmodel = BaseQModel.__new__(BaseQModel)
    qmodel.model = _RecorderModel()
    qmodel.tokenizer = _PromptTokenizer()

    out = qmodel.generate("hello", max_new_tokens=1)

    assert out.device == torch.device("cpu")
