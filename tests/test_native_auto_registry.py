# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-local registry resolves only vendored or framework classes."""

import json

import pytest

from gptqmodel.models.ports.native import auto


def _checkpoint(path, model_type, tokenizer_class=None, processor_class=None):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    if tokenizer_class is not None:
        (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": tokenizer_class}))
    if processor_class is not None:
        (path / "processor_config.json").write_text(json.dumps({"processor_class": processor_class}))
    return path


def _is_vendored(cls):
    return cls.__module__.startswith("gptqmodel.models.ports.native.")


def test_lazy_mapping_enumerates_the_registry_table():
    mapping = auto.CONFIG_MAPPING
    table = auto._local.CONFIG
    assert len(mapping) == len(table)
    assert list(mapping) == list(table)
    assert list(mapping.keys()) == list(table.keys())
    assert list(mapping.items()) == list(table.items())
    assert list(mapping.values()) == list(table.values())


@pytest.mark.parametrize("declared", ["Qwen2Tokenizer", "Qwen2TokenizerFast"])
def test_declared_tokenizer_class_resolves_to_vendored_class(tmp_path, declared):
    cls = auto.NativeTokenizer.tokenizer_class(str(_checkpoint(tmp_path, "qwen3", tokenizer_class=declared)))
    assert cls.__name__ == "Qwen2Tokenizer" and cls.__module__ == "tokenicer.compat.native.tokenization_qwen2"


@pytest.mark.parametrize("model_type, provider", [
    ("bart", "RobertaTokenizer"),
    ("gemma", "GemmaTokenizer"),
    ("gpt2", "GPT2Tokenizer"),
    ("idefics2", "LlamaTokenizer"),
    ("roberta", "RobertaTokenizer"),
])
def test_native_and_standalone_tokenizers_share_provider(tmp_path, model_type, provider):
    from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

    path = _checkpoint(tmp_path, model_type)
    selected = auto.NativeTokenizer.tokenizer_class(str(path))
    assert selected.__name__ == provider
    assert selected is tokenizer_class_from_name(provider)
    assert selected.__module__.startswith("tokenicer.compat.tokenization.")


def test_llama_tokenizer_selection_uses_checkpoint_declaration(tmp_path):
    from gptqmodel_torch.runtime.tokenization import TokenizersBackend
    from gptqmodel_torch.tokenization.legacy_llama import LlamaTokenizer

    default = _checkpoint(tmp_path / "default", "llama")
    declared = _checkpoint(tmp_path / "declared", "llama", tokenizer_class="LlamaTokenizer")
    assert auto.NativeTokenizer.tokenizer_class(str(default)) is TokenizersBackend
    assert auto.NativeTokenizer.tokenizer_class(str(declared)) is TokenizersBackend
    assert auto.NativeTokenizer.tokenizer_class(str(declared), use_fast=False) is LlamaTokenizer


def test_declared_fast_tokenizer_resolves_to_package_backend(tmp_path):
    from gptqmodel.models.ports.runtime import TokenizersBackend

    cls = auto.NativeTokenizer.tokenizer_class(str(_checkpoint(tmp_path, "qwen3", tokenizer_class="PreTrainedTokenizerFast")))
    assert cls is TokenizersBackend


def test_declared_pretrainedtokenizer_alias_resolves_like_transformers(tmp_path):
    """Transformers maps the resolved ``PythonBackend`` name to ``TokenizersBackend``."""

    from transformers.models.auto.tokenization_auto import tokenizer_class_from_name

    assert tokenizer_class_from_name("PreTrainedTokenizer").__name__ == "PythonBackend"
    cls = auto.NativeTokenizer.tokenizer_class(
        str(_checkpoint(tmp_path, "bailing_moe", tokenizer_class="PreTrainedTokenizer"))
    )
    assert cls.__name__ == "TokenizersBackend"


def test_unknown_or_model_family_tokenizer_name_never_resolves_to_transformers_models(tmp_path):
    # An unknown name falls back to the model_type default; a non-vendored model-family
    # name is never imported from transformers.models.
    for declared in ("EvilTokenizer", "BertTokenizer"):
        cls = auto.NativeTokenizer.tokenizer_class(str(_checkpoint(tmp_path / declared, "qwen3", tokenizer_class=declared)))
        assert not cls.__module__.startswith("transformers.models.")


def test_missing_tokenizer_config_uses_model_type_default(tmp_path):
    cls = auto.NativeTokenizer.tokenizer_class(str(_checkpoint(tmp_path, "qwen3")))
    assert not cls.__module__.startswith("transformers.models.")


def test_declared_processor_class_is_resolved_from_vendored_classes():
    cls = auto._by_name("Glm46VProcessor")
    assert cls is not None and _is_vendored(cls)
    assert auto._by_name("BertModel") is None


def test_loaders_reject_native_transformers_configs():
    from transformers import Qwen2Config

    with pytest.raises(TypeError, match="not a vendored GPT-QModel config"):
        auto.NativeForCausalLM.build(Qwen2Config(num_hidden_layers=1))


def _tiny_dots3_note_config():
    spec = json.loads((
        __import__("pathlib").Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity" / "dots3_note.json"
    ).read_text())
    return auto.CONFIG_MAPPING["dots3_note"].from_dict(dict(spec["config"]))


def test_composite_config_builds_text_task_class_from_text_config(tmp_path):
    """Like Transformers' auto factory, a task class declared on ``text_config``
    is built from the composite config's text sub-config (with its quantization config)."""

    config = _tiny_dots3_note_config()
    config.quantization_config = {"quant_method": "gptq", "bits": 4}
    model = auto.NativeForCausalLM.build(config)
    assert type(model).__name__ == "Dots3NoteForCausalLM" and _is_vendored(type(model))
    assert type(model.config) is type(config.text_config)
    assert model.config.quantization_config == {"quant_method": "gptq", "bits": 4}

    del model.config.quantization_config
    model.save(tmp_path)
    reloaded = auto.NativeForCausalLM.load(tmp_path, config=_tiny_dots3_note_config())
    assert type(reloaded.config) is type(config.text_config)
    assert list(reloaded.state_dict()) == list(model.state_dict())


def test_composite_task_class_keeps_the_composite_config():
    config = _tiny_dots3_note_config()
    model_class = auto.NativeModel._model_class(config)
    assert model_class.config_class is type(config)
    assert auto.NativeModel._task_config(model_class, config) is config


def test_tokenizer_alias_lookup_does_not_accept_processor_classes(tmp_path):
    from gptqmodel.models.ports.runtime import TokenizersBackend

    path = _checkpoint(tmp_path, "iquestloopcoder", tokenizer_class="Glm46VProcessor")
    assert auto.NativeTokenizer.tokenizer_class(str(path)) is TokenizersBackend
