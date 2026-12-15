# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package model base exposes the Transformers 5.26 PreTrainedModel API."""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PreTrainedModel as FrameworkModel

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime import model_base
from gptqmodel.models.ports.runtime.model_base import PreTrainedModel


REPORTED_METHODS = (
    "active_adapters",
    "add_adapter",
    "add_model_tags",
    "delete_adapter",
    "dequantize",
    "disable_adapters",
    "enable_adapters",
    "enable_peft_hotswap",
    "get_adapter_state_dict",
    "get_correct_attn_implementation",
    "get_correct_experts_implementation",
    "get_init_context",
    "get_memory_footprint",
    "get_position_embeddings",
    "is_backend_compatible",
    "load_adapter",
    "mark_tied_weights_as_initialized",
    "named_non_persistent_buffers",
    "num_parameters",
    "push_to_hub",
    "register_for_auto_class",
    "reset_kernels",
    "resize_position_embeddings",
    "retrieve_modules_from_names",
    "set_adapter",
    "set_attn_implementation",
    "set_decoder",
    "set_encoder",
    "set_use_kernels",
    "warn_if_padding_and_no_attention_mask",
)

REPORTED_PROPERTIES = (
    "can_record_outputs",
    "dummy_inputs",
    "fsdp_size",
    "kernels_mode",
    "model_tags",
    "supports_context_parallel",
    "supports_pp_plan",
    "supports_tp_plan",
    "tp_size",
    "use_kernels",
)


def tiny_config(**overrides):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "attn_implementation": "eager",
    }
    values.update(overrides)
    return LlamaConfig(**values)


def tiny_model(**overrides):
    torch.manual_seed(0)
    return LlamaForCausalLM(tiny_config(**overrides)).eval()


class _NoSdpa(PreTrainedModel):
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False

    def __init__(self, config):
        super().__init__(config)


def test_model_base_matches_transformers_public_api():
    for name in (*REPORTED_METHODS, *REPORTED_PROPERTIES):
        assert hasattr(PreTrainedModel, name), name
    missing = {
        name for name in dir(FrameworkModel) if not name.startswith("_") and not hasattr(PreTrainedModel, name)
    }
    assert not missing

    model = tiny_model()
    for name in (*REPORTED_METHODS, *REPORTED_PROPERTIES):
        assert hasattr(model, name), name


def test_attention_implementation_validation_and_switching():
    model = tiny_model()
    assert model.get_correct_attn_implementation(None) == "sdpa"
    assert model.get_correct_attn_implementation("eager") == "eager"
    assert model.get_correct_attn_implementation("sdpa") == "sdpa"
    with pytest.raises(ValueError, match="not supported"):
        model.get_correct_attn_implementation("not_a_backend")

    model.set_attn_implementation("eager")
    assert model.config._attn_implementation == "eager"
    model.set_attn_implementation("sdpa")
    assert model.config._attn_implementation == "sdpa"
    model.set_attn_implementation({"": "eager"})
    assert model.config._attn_implementation == "eager"
    with pytest.raises(ValueError, match="not supported"):
        model.set_attn_implementation("not_a_backend")
    assert model.config._attn_implementation == "eager"

    unsupported = _NoSdpa(tiny_config(attn_implementation=None))
    assert unsupported.config._attn_implementation == "eager"
    assert unsupported.get_correct_attn_implementation(None) == "eager"
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        unsupported.get_correct_attn_implementation("sdpa")
    with pytest.raises(ValueError, match="Flash Attention 2"):
        unsupported.get_correct_attn_implementation("flash_attention_2")
    with pytest.raises(ValueError, match="flex_attention"):
        unsupported.get_correct_attn_implementation("flex_attention")


def test_experts_implementation_selection():
    model = tiny_model()
    assert model.get_correct_experts_implementation("eager") == "eager"
    assert model.get_correct_experts_implementation("grouped_mm") == "grouped_mm"
    with pytest.raises(ValueError, match="experts_implementation"):
        model.get_correct_experts_implementation("not_an_implementation")
    model.set_experts_implementation("eager")
    assert model.config._experts_implementation == "eager"

    class _UnsupportedExperts(PreTrainedModel):
        _can_set_experts_implementation_cached_value = False

    unsupported = _UnsupportedExperts(tiny_config())
    assert unsupported.get_correct_experts_implementation(None) == "eager"
    with pytest.raises(ValueError, match="does not support setting experts implementation"):
        unsupported.get_correct_experts_implementation("grouped_mm")


def test_memory_and_parameter_helpers_match_manual_counts():
    model = tiny_model()
    model.register_buffer("persistent_buffer", torch.zeros(3), persistent=True)
    model.register_buffer("ephemeral_buffer", torch.zeros(5), persistent=False)

    expected_params = sum(param.numel() * param.element_size() for param in model.parameters())
    expected_buffers = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    assert model.get_memory_footprint() == expected_params + expected_buffers
    assert model.get_memory_footprint(return_buffers=False) == expected_params

    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    embedding_names = {
        f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Embedding)
    }
    non_embedding = sum(
        param.numel() for name, param in model.named_parameters() if name not in embedding_names
    )
    assert model.num_parameters() == total
    assert model.num_parameters(only_trainable=True) == trainable
    assert model.num_parameters(exclude_embeddings=True) == non_embedding

    non_persistent = dict(model.named_non_persistent_buffers())
    assert "ephemeral_buffer" in non_persistent
    assert "persistent_buffer" not in non_persistent
    assert torch.equal(non_persistent["ephemeral_buffer"], torch.zeros(5))


def test_module_lookup_encoder_decoder_and_position_embedding_errors():
    model = tiny_model()
    target = model.model.layers[0].self_attn.q
    target_name = next(name for name, module in model.named_modules() if module is target)
    assert model.retrieve_modules_from_names([f"{target_name}.weight"]) == [target]
    relative_name = target_name.removeprefix(f"{model.base_model_prefix}.")
    assert model.retrieve_modules_from_names([f"{relative_name}.weight"], remove_prefix=True) == [target]
    assert model.model.retrieve_modules_from_names([f"{target_name}.weight"], add_prefix=True) == [target]

    encoder = nn.Linear(4, 4)
    decoder = nn.Linear(4, 4)
    model.vision_tower = nn.Linear(2, 2)
    model.set_encoder(encoder, modality="image")
    assert model.get_encoder("image") is encoder
    model.decoder = nn.Linear(4, 4)
    model.set_decoder(decoder)
    assert model.get_decoder() is decoder
    with pytest.raises(ValueError, match="modality"):
        model.set_encoder(encoder, modality="unknown")
    with pytest.raises(ValueError, match="modality"):
        model.get_encoder("unknown")
    with pytest.raises(NotImplementedError):
        model.get_position_embeddings()
    with pytest.raises(NotImplementedError):
        model.resize_position_embeddings(8)


def test_backend_compatibility_and_tags():
    assert LlamaForCausalLM.is_backend_compatible() is True
    assert PreTrainedModel.is_backend_compatible() is False
    model = tiny_model()
    model.add_model_tags("custom")
    model.add_model_tags(["custom", "other"])
    assert model.model_tags == ["custom", "other"]


def test_push_to_hub_forwards_model_tags(monkeypatch):
    from transformers.utils import PushToHubMixin

    model = tiny_model()
    model.add_model_tags("base")
    captured = {}

    def fake_push_to_hub(self, repo_id, **kwargs):
        captured["repo_id"] = repo_id
        captured["tags"] = kwargs.get("tags")
        return "pushed"

    monkeypatch.setattr(PushToHubMixin, "push_to_hub", fake_push_to_hub)
    assert model.push_to_hub("org/model", tags=["extra"]) == "pushed"
    assert captured == {"repo_id": "org/model", "tags": ["base", "extra"]}


def test_padding_warning(caplog):
    model = tiny_model(pad_token_id=0)
    model.config.bos_token_id = None
    model.config.eos_token_id = None
    model_base.logger.warning_once.cache_clear()
    with caplog.at_level(logging.WARNING, logger=model_base.__name__):
        model.warn_if_padding_and_no_attention_mask(torch.tensor([[1, 2, 0]]), None)
    assert "attention_mask" in caplog.text

    caplog.clear()
    model_base.logger.warning_once.cache_clear()
    with caplog.at_level(logging.WARNING, logger=model_base.__name__):
        model.warn_if_padding_and_no_attention_mask(torch.tensor([[1, 2, 0]]), torch.ones(1, 3))
    assert "attention_mask" not in caplog.text


def test_tied_weight_initialization_marking():
    class _CustomCodeModel(PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.model = nn.Module()
            self.model.token_embedding = nn.Embedding(8, 4)
            self.lm_head = nn.Linear(4, 8, bias=False)

    model = _CustomCodeModel(tiny_config())
    model.all_tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    model.model.token_embedding.weight._is_hf_initialized = True
    loading_info = SimpleNamespace(missing_keys={"lm_head.weight", "model.token_embedding.weight"})
    model.mark_tied_weights_as_initialized(loading_info)
    assert model.lm_head.weight._is_hf_initialized
    assert loading_info.missing_keys == {"lm_head.weight"}

    native = tiny_model()
    assert native.is_custom_code() is False
    native.all_tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    loading_info = SimpleNamespace(missing_keys={"lm_head.weight"})
    native.mark_tied_weights_as_initialized(loading_info)
    assert native.lm_head.weight._is_hf_initialized
    assert loading_info.missing_keys == {"lm_head.weight"}


def test_init_context_dequantize_and_auto_class_errors():
    model = tiny_model()
    contexts = type(model).get_init_context(torch.float32, False, False, False, None)
    assert isinstance(contexts, list) and contexts

    with pytest.raises(ValueError, match="dequantize"):
        model.dequantize()
    model.hf_quantizer = SimpleNamespace(dequantize=lambda module, dtype=None: ("dequantized", dtype))
    assert model.dequantize(dtype=torch.float16) == ("dequantized", torch.float16)

    with pytest.raises(NotImplementedError):
        LlamaForCausalLM.register_for_auto_class()


def test_kernel_helpers_and_adapter_surface():
    model = tiny_model()
    assert model.use_kernels is False
    assert model.kernels_mode is None
    assert model.reset_kernels() is False
    model.set_use_kernels(False)
    with pytest.raises(NotImplementedError):
        model.set_use_kernels(True)
    with pytest.raises(NotImplementedError):
        model.kernels_mode = "inference"
    model.kernels_mode = None
    with pytest.raises(NotImplementedError):
        model.use_kernels = True
    assert isinstance(model.dummy_inputs, dict) and "input_ids" in model.dummy_inputs
    assert isinstance(model.can_record_outputs, dict)
    assert model.tp_size is None
    assert model.fsdp_size is None
    assert isinstance(model.supports_tp_plan, bool)
    assert isinstance(model.supports_pp_plan, bool)
    assert isinstance(model.supports_context_parallel, bool)

    for name in (
        "active_adapters",
        "add_adapter",
        "delete_adapter",
        "disable_adapters",
        "enable_adapters",
        "enable_peft_hotswap",
        "get_adapter_state_dict",
        "load_adapter",
        "set_adapter",
        "push_to_hub",
    ):
        assert callable(getattr(model, name)), name
    for name, args in (
        ("active_adapters", ()),
        ("set_adapter", ("default",)),
        ("disable_adapters", ()),
        ("enable_adapters", ()),
        ("get_adapter_state_dict", ()),
    ):
        with pytest.raises((ValueError, ImportError)):
            getattr(model, name)(*args)
