# SPDX-License-Identifier: Apache-2.0
"""Characterization pins for the layer-wise device assignment builder.

The builder was a closure inside ``ModelLoader.from_quantized`` and no test
reached it. These maps were recorded from that closure on origin/main before
the hoist; the module-level function must reproduce them for meta and CPU
models, explicit device pools, budgets and offload entries.
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from gptqmodel import BACKEND
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.loader import _build_layerwise_assignment, _module_tensor_bytes
from gptqmodel.weight_loader import Placement


TWO_DEVICES = (torch.device("cuda:0"), torch.device("cuda:1"))


def _llama(meta: bool = False, tied: bool = False) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        tie_word_embeddings=tied,
    )
    model = LlamaForCausalLM(config)
    if meta:
        model.to("meta")
    return model


def _gpt2() -> GPT2LMHeadModel:
    return GPT2LMHeadModel(
        GPT2Config(vocab_size=128, n_positions=64, n_embd=64, n_layer=2, n_head=4)
    )


def _budget(pairs):
    return Placement.budget(pairs).rules[""]


def _llama_ignores(model):
    # Same shape the loader passes: ``[cls.lm_head] + cls.get_base_modules(model)``.
    return [LlamaQModel.lm_head] + LlamaQModel.get_base_modules(model)


def _build(model, device, layers, ignores, budget=None, num_gpus=None, output_head_name=None):
    kwargs = {}
    if output_head_name is not None:
        kwargs["output_head_name"] = output_head_name
    return _build_layerwise_assignment(
        model,
        device,
        layers,
        ignores,
        BACKEND.TORCH,
        num_gpus=num_gpus,
        budget=budget,
        **kwargs,
    )


def _split_budget(model):
    embed = _module_tensor_bytes(model.model.embed_tokens)
    layer = _module_tensor_bytes(model.model.layers[0])
    return embed + layer // 2


def test_meta_model_round_robins_across_two_devices():
    model = _llama(meta=True)
    assert _build(
        model, TWO_DEVICES, list(model.model.layers), _llama_ignores(model)
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cuda:1",
        "lm_head": "cuda:1",
        "model.norm": "cuda:1",
        "model.rotary_emb": "cuda:1",
    }


def test_explicit_num_gpus_matches_the_resolved_pool():
    model = _llama(meta=True)
    layers = list(model.model.layers)
    ignores = _llama_ignores(model)
    assert _build(model, TWO_DEVICES, layers, ignores, num_gpus=2) == _build(
        model, TWO_DEVICES, layers, ignores
    )


def test_cpu_model_gets_the_same_names_for_the_same_pool():
    model = _llama()
    assert _build(
        model, TWO_DEVICES, list(model.model.layers), _llama_ignores(model)
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cuda:1",
        "lm_head": "cuda:1",
        "model.norm": "cuda:1",
        "model.rotary_emb": "cuda:1",
    }


def test_cpu_only_pool_places_everything_on_cpu():
    model = _llama()
    assert _build(
        model, "cpu", list(model.model.layers), _llama_ignores(model)
    ) == {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "cpu",
        "lm_head": "cpu",
        "model.norm": "cpu",
        "model.rotary_emb": "cpu",
    }


def test_tied_head_follows_the_input_embedding():
    model = _llama(meta=True, tied=True)
    assert _build(
        model, TWO_DEVICES, list(model.model.layers), _llama_ignores(model)
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cuda:1",
        "lm_head": "cuda:0",
        "model.norm": "cuda:1",
        "model.rotary_emb": "cuda:1",
    }


def test_ignore_modules_that_are_module_objects_are_assigned():
    model = _llama(meta=True)
    assert _build(
        model,
        TWO_DEVICES,
        list(model.model.layers),
        [model.lm_head, model.model.norm, model.model.rotary_emb],
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cuda:1",
        "lm_head": "cuda:1",
        "model.norm": "cuda:1",
        "model.rotary_emb": "cuda:1",
    }


def test_ignored_module_inside_a_layer_follows_that_layer():
    model = _llama(meta=True)
    assert _build(
        model,
        TWO_DEVICES,
        list(model.model.layers),
        [model.model.layers[0].self_attn, model.model.layers[1].mlp],
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cuda:1",
        "model.layers.0.self_attn": "cuda:0",
        "model.layers.1.mlp": "cuda:1",
        "lm_head": "cuda:1",
        "model.norm": "cuda:1",
        "model.rotary_emb": "cuda:1",
    }


def test_two_device_budget_spills_layers_but_keeps_the_head():
    model = _llama(meta=True)
    assert _build(
        model,
        TWO_DEVICES,
        list(model.model.layers),
        _llama_ignores(model),
        budget=_budget({"cuda:0": _split_budget(model), "cuda:1": 1 << 30}),
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:1",
        "model.layers.1": "cuda:1",
        "lm_head": "cuda:0",
        "model.norm": "cuda:0",
        "model.rotary_emb": "cuda:0",
    }



def test_cpu_offload_budget_places_layers_on_cpu():
    model = _llama(meta=True)
    assert _build(
        model,
        TWO_DEVICES,
        list(model.model.layers),
        _llama_ignores(model),
        budget=_budget({"cuda:0": _split_budget(model), "cpu": 1 << 30}),
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cpu",
        "model.layers.1": "cpu",
        "lm_head": "cuda:0",
        "model.norm": "cuda:0",
        "model.rotary_emb": "cuda:0",
    }


def test_cpu_offload_budget_with_module_ignores():
    model = _llama(meta=True)
    assert _build(
        model,
        TWO_DEVICES,
        list(model.model.layers),
        [model.lm_head, model.model.norm, model.model.rotary_emb],
        budget=_budget({"cuda:0": _split_budget(model), "cpu": 1 << 30}),
    ) == {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cpu",
        "model.layers.1": "cpu",
        "lm_head": "cuda:0",
        "model.norm": "cuda:0",
        "model.rotary_emb": "cuda:0",
    }


def test_all_cpu_budget_places_everything_on_cpu():
    model = _llama(meta=True)
    assert _build(
        model,
        TWO_DEVICES,
        list(model.model.layers),
        _llama_ignores(model),
        budget=_budget({"cpu": 1 << 30}),
    ) == {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "cpu",
        "lm_head": "cpu",
        "model.norm": "cpu",
        "model.rotary_emb": "cpu",
    }


def test_gpt2_layer_prefix_and_tied_head_on_a_cpu_pool():
    model = _gpt2()
    assert _build(
        model, "cpu", list(model.transformer.h), ["lm_head", "transformer.ln_f"]
    ) == {
        "transformer.wte": "cpu",
        "transformer.wpe": "cpu",
        "transformer.h.0": "cpu",
        "transformer.h.1": "cpu",
        "transformer.ln_f": "cpu",
        "lm_head": "cpu",
    }


def test_disk_budget_is_rejected():
    model = _llama(meta=True)
    try:
        _build(
            model,
            TWO_DEVICES,
            list(model.model.layers),
            _llama_ignores(model),
            budget=_budget({"disk": 1 << 30}),
        )
    except ValueError as exc:
        assert str(exc) == (
            "A quantized load cannot budget `disk`; use `cpu` for offload."
        )
    else:
        raise AssertionError("disk budget was accepted")


def test_name_and_module_ignore_lists_agree_for_a_tied_head():
    model = _llama(meta=True, tied=True)
    name_ignores = _llama_ignores(model)
    module_ignores = [model.lm_head] + [
        model.get_submodule(name) for name in LlamaQModel.get_base_modules(model)
    ]
    by_name = _build(model, TWO_DEVICES, list(model.model.layers), name_ignores)
    by_module = _build(model, TWO_DEVICES, list(model.model.layers), module_ignores)
    assert by_name == by_module
    assert by_name["lm_head"] == "cuda:0"


@pytest.mark.parametrize("aux_capacity", [15, 16])
def test_quantized_layerwise_budget_accounts_for_independent_final_norm(aux_capacity):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(2, 2, device="meta")
            self.layers = torch.nn.ModuleList([
                torch.nn.Linear(2, 2, bias=False, device="meta"),
            ])
            self.norm = torch.nn.LayerNorm(2, device="meta")

        def get_input_embeddings(self):
            return self.embed

    model = TinyModel()
    budget = _budget({"cuda:0": 32, "cuda:1": aux_capacity})
    if aux_capacity == 15:
        with pytest.raises(ValueError, match="placement budget"):
            _build(model, TWO_DEVICES, list(model.layers), [model.norm], budget)
        return
    assignment = _build(model, TWO_DEVICES, list(model.layers), [model.norm], budget)
    assert assignment == {"embed": "cuda:0", "layers.0": "cuda:0", "norm": "cuda:1"}


class _CustomOutputHeadModel(torch.nn.Module):
    def __init__(self, *, head_name="output", tied=False, expose_getter=True):
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False)])
        head = torch.nn.Linear(4, 8, bias=True)
        if tied:
            head.weight = self.embed.weight
        setattr(self, head_name, head)
        self.aux = torch.nn.Linear(4, 5, bias=False)
        self._head_name = head_name
        self._expose_getter = expose_getter

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        if not self._expose_getter:
            return None
        return getattr(self, self._head_name)


@pytest.mark.parametrize(
    ("tied", "budget_bytes"),
    [
        (True, 128 + 64 + 100),
        (False, 128 + 64 + 200),
    ],
)
def test_custom_output_head_is_reserved_under_budget(tied, budget_bytes):
    model = _CustomOutputHeadModel(tied=tied)
    assignment = _build(
        model,
        TWO_DEVICES,
        list(model.layers),
        [model.aux],
        budget=_budget({"cuda:0": budget_bytes, "cuda:1": 1 << 30}),
        num_gpus=2,
    )
    assert assignment["embed"] == "cuda:0"
    assert assignment["output"] == "cuda:0"
    assert assignment["aux"] == "cuda:1"


def test_custom_output_head_name_without_getter_is_reserved_under_budget():
    model = _CustomOutputHeadModel(head_name="proj", expose_getter=False)
    assignment = _build(
        model,
        TWO_DEVICES,
        list(model.layers),
        [model.aux],
        budget=_budget({"cuda:0": 128 + 64 + 200, "cuda:1": 1 << 30}),
        num_gpus=2,
    )
    assert assignment["proj"] == "cuda:0"
    assert assignment["aux"] == "cuda:1"


def test_explicit_output_head_name_is_reserved_under_budget():
    model = _CustomOutputHeadModel(head_name="readout", expose_getter=False)
    assignment = _build(
        model,
        TWO_DEVICES,
        list(model.layers),
        [model.aux],
        budget=_budget({"cuda:0": 128 + 64 + 200, "cuda:1": 1 << 30}),
        num_gpus=2,
        output_head_name="readout",
    )
    assert assignment["readout"] == "cuda:0"
    assert assignment["aux"] == "cuda:1"
