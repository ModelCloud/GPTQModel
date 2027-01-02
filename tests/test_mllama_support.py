# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import threading
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.mllama import MLlamaQModel, MLlamaTextQModel
from gptqmodel.models.ports.native.mllama.configuration_mllama import MllamaTextConfig
from gptqmodel.models.ports.native.mllama.modeling_mllama import MllamaCrossAttnDecoderLayer as NativeLayer
from gptqmodel.models.ports.native.mllama.modeling_mllama import MllamaForCausalLM
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import find_modules, get_layers_with_prefixes
from gptqmodel.weight_loader.translate import CheckpointTranslator


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 4, bias=False)
        self.k = nn.Linear(4, 4, bias=False)
        self.v = nn.Linear(4, 4, bias=False)
        self.out = nn.Linear(4, 4, bias=False)


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(4, 4, bias=False)
        self.up = nn.Linear(4, 4, bias=False)
        self.down = nn.Linear(4, 4, bias=False)


class _DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(4)
        self.self_attn = _Attn()
        self.post_attn_layernorm = nn.LayerNorm(4)
        self.mlp = _MLP()
        self.last_kwargs = None

    def forward(self, hidden_states, **kwargs):
        self.last_kwargs = kwargs
        return hidden_states


class MllamaCrossAttnDecoderLayer(_DecoderLayer):
    keep_dense_during_quantization = NativeLayer.keep_dense_during_quantization


class LegacyCrossAttnDecoderLayer(MllamaCrossAttnDecoderLayer):
    pass


class _Rotary(nn.Module):
    def forward(self, x, position_ids=None):
        shape = (*x.shape[:2], x.shape[-1] // 2)
        return x.new_zeros(shape), x.new_zeros(shape)


class _RecordingEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(8, 4, device="meta"))
        self.last_input_device = None

    def forward(self, input_ids):
        self.last_input_device = input_ids.device
        return torch.zeros((*input_ids.shape, 4))


class _LanguageModel(nn.Module):
    def __init__(self, layers=None):
        super().__init__()
        self.token_embedding = nn.Embedding(8, 4)
        self.layers = nn.ModuleList(layers or [_DecoderLayer(), _DecoderLayer()])
        self.norm = nn.LayerNorm(4)
        self.rotary_emb = _Rotary()
        # `run_input_capture` forwards the live text config to the mask builder.
        self.config = SimpleNamespace(
            model_type="mllama_text_model",
            resolved_attn="eager",
            hidden_size=4,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=4,
            layer_types=["full_attention", "full_attention"],
            sliding_window=None,
        )


class _CurrentMllamaWrapper(nn.Module):
    def __init__(self, language_model=None):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = language_model or _LanguageModel()
        self.model.vision_model = nn.Identity()
        self.model.multi_modal_projector = nn.Linear(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 4, bias=False)


class _LegacyMllamaWrapper(nn.Module):
    def __init__(self, language_model=None):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = language_model or _LanguageModel()
        self.lm_head = nn.Linear(4, 4, bias=False)


def _loader_selected_modules(model):
    qcfg = SimpleNamespace(lm_head=False, dynamic=None)
    config = SimpleNamespace()
    extract_layers_node = MLlamaQModel.extract_layers_node()
    ignore_modules = [MLlamaQModel.lm_head] + MLlamaQModel.get_base_modules(model)
    simple_layer_modules = MLlamaQModel.simple_layer_modules(config, qcfg)
    modules = find_modules(model)

    for name in list(modules.keys()):
        if not any(name.startswith(prefix) for prefix in extract_layers_node) or any(
            name.startswith(ignore_module) for ignore_module in ignore_modules
        ) or all(
            not name.endswith(ignore_module)
            for sublist in simple_layer_modules
            for ignore_module in sublist
        ):
            del modules[name]
            continue

        if not MLlamaQModel.should_quantize_module(model, name, modules[name], qcfg):
            del modules[name]

    return modules


def test_mllama_module_tree_supports_current_transformers_layout():
    model = _CurrentMllamaWrapper()

    layers, layer_names = get_layers_with_prefixes(
        model,
        MLlamaQModel.extract_layers_node(),
    )

    assert MLlamaQModel.extract_layers_node()[0] == "model.language_model.layers"
    assert len(layers) == 2
    assert layer_names == [
        "model.language_model.layers.0",
        "model.language_model.layers.1",
    ]
    assert MLlamaQModel.pre_lm_head_norm_module == "model.language_model.norm"
    base_modules = set(MLlamaQModel.get_base_modules(model))
    assert "model.vision_model" in base_modules
    assert "model.multi_modal_projector" in base_modules


def test_mllama_module_tree_keeps_legacy_language_model_layout():
    model = _LegacyMllamaWrapper()

    layers, layer_names = get_layers_with_prefixes(
        model,
        MLlamaQModel.extract_layers_node(),
    )

    assert len(layers) == 2
    assert layer_names == [
        "language_model.model.layers.0",
        "language_model.model.layers.1",
    ]


def test_mllama_loader_selection_skips_current_cross_attention_decoder_layers():
    model = _CurrentMllamaWrapper(
        _LanguageModel(layers=[_DecoderLayer(), MllamaCrossAttnDecoderLayer()])
    )

    modules = _loader_selected_modules(model)

    assert "model.language_model.layers.0.mlp.down" in modules
    assert "model.language_model.layers.0.self_attn.q" in modules
    assert "model.language_model.layers.1.mlp.down" not in modules
    assert "model.language_model.layers.1.self_attn.q" not in modules


def test_mllama_loader_selection_skips_legacy_cross_attention_decoder_layers():
    model = _LegacyMllamaWrapper(
        _LanguageModel(layers=[_DecoderLayer(), LegacyCrossAttnDecoderLayer()])
    )

    modules = _loader_selected_modules(model)

    assert "language_model.model.layers.0.mlp.down" in modules
    assert "language_model.model.layers.0.self_attn.q" in modules
    assert "language_model.model.layers.1.mlp.down" not in modules
    assert "language_model.model.layers.1.self_attn.q" not in modules


def test_mllama_quantize_layer_skips_cross_attention_decoder_layers():
    qcfg = SimpleNamespace()

    unrelated = type("MllamaCrossAttentionDecoderLayer", (_DecoderLayer,), {})
    assert MLlamaQModel.should_quantize_layer(unrelated(), "layers.0", 0, qcfg)
    assert MLlamaQModel.should_quantize_layer(_DecoderLayer(), "layers.0", 0, qcfg)
    assert not MLlamaQModel.should_quantize_layer(
        LegacyCrossAttnDecoderLayer(),
        "layers.1",
        1,
        qcfg,
    )


def test_mllama_pre_quantize_hooks_materialize_text_input_modules():
    instance = object.__new__(MLlamaQModel)
    nn.Module.__init__(instance)
    instance.model = _CurrentMllamaWrapper()
    instance.quantize_config = SimpleNamespace(
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False, path='/tmp/unused'),
    )
    instance._checkpoint_source_lock = threading.RLock()
    instance.checkpoint_source = None

    instance.pre_quantize_generate_hook_start()
    instance.pre_quantize_generate_hook_end()

    language_model = instance.model.model.language_model
    assert language_model.token_embedding.weight.device.type == "cpu"
    assert next(language_model.rotary_emb.parameters(), None) is None


def test_mllama_run_input_capture_calls_first_decoder_layer_directly():
    instance = object.__new__(MLlamaQModel)
    nn.Module.__init__(instance)
    instance.model = _CurrentMllamaWrapper()
    instance.quantize_config = SimpleNamespace(
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False, path='/tmp/unused'),
    )
    instance._checkpoint_source_lock = threading.RLock()
    instance.checkpoint_source = None

    example = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "attention_mask": torch.ones((1, 3), dtype=torch.bool),
    }

    instance.pre_quantize_generate_hook_start()
    instance.run_input_capture(example, use_cache=False, data_device=torch.device("cpu"))

    first_layer = instance.model.model.language_model.layers[0]
    assert first_layer.last_kwargs["attention_mask"] is None
    assert first_layer.last_kwargs["position_ids"].shape == (1, 3)
    assert first_layer.last_kwargs["position_embeddings"][0].shape == (1, 3, 2)


def test_mllama_lazy_turtle_conversion_map_matches_checkpoint_prefixes():
    renamings = CheckpointTranslator._normalize_runtime_to_checkpoint_renamings(
        MLlamaQModel.resolve_checkpoint_map(target_model=_CurrentMllamaWrapper())
    )

    def convert(path):
        out = [path]
        for renaming in renamings:
            renamed, _ = renaming.rename_source_key(path)
            out.append(renamed)
        return out

    assert "language_model.model.token_embedding" in convert("model.language_model.token_embedding")
    assert "language_model.model.layers.0" in convert("model.language_model.layers.0")
    assert "language_model.lm_head" in convert("lm_head")
    assert "vision_model" in convert("model.vision_model")
    assert "multi_modal_projector" in convert("model.multi_modal_projector")


def test_mllama_run_input_capture_moves_input_ids_to_embedding_device():
    instance = object.__new__(MLlamaQModel)
    nn.Module.__init__(instance)
    instance.model = _CurrentMllamaWrapper()
    instance.quantize_config = SimpleNamespace(
        placement=PlacementConfig(device="meta"),
        offload=OffloadConfig(enabled=False, path='/tmp/unused'),
    )

    embedding = _RecordingEmbedding()
    language_model = instance.model.model.language_model
    language_model.token_embedding = embedding

    example = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "attention_mask": torch.ones((1, 3), dtype=torch.bool),
    }

    instance.run_input_capture(example, use_cache=False, data_device=torch.device("cpu"))

    assert embedding.last_input_device == torch.device("meta")


def _tiny_mllama_text_config():
    return MllamaTextConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def test_mllama_text_config_resolves_to_causal_lm():
    # Transformers' causal-LM table has no mllama_text_model entry; the
    # definition binds the vendored MllamaForCausalLM directly.
    model = MLlamaTextQModel.loader.build(_tiny_mllama_text_config())
    assert isinstance(model, MllamaForCausalLM)


def test_mllama_text_layout_resolves_to_inner_decoder():
    model = MLlamaTextQModel.loader.build(_tiny_mllama_text_config())

    language_model = MLlamaTextQModel._resolve_language_model(model)

    assert language_model is model.model
    assert language_model.layers is not None
    assert model.get_submodule(MLlamaTextQModel.pre_lm_head_norm_module) is language_model.norm

    layers, layer_names = get_layers_with_prefixes(model, MLlamaTextQModel.extract_layers_node())
    assert layer_names == ["model.layers.0", "model.layers.1"]
    assert layers[0] is language_model.layers[0]


def test_mllama_tile_bias_masks_visible_queries_only():
    from gptqmodel_torch.mllama_layers import image_visibility

    # Query rows represent two images with two tiles each. Generation
    # consumes only the last three queries of the accumulated mask.
    mask = torch.tensor([[[[1, 1], [1, 1]], [[1, 0], [0, 1]], [[0, 0], [0, 0]], [[0, 1], [1, 0]]]])
    minimum = torch.finfo(torch.bfloat16).min
    bias, rows = image_visibility(mask, 2, 3, torch.bfloat16)
    expected = torch.tensor([[[
        [0, 0, minimum, minimum, minimum, minimum, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [minimum, minimum, 0, 0, 0, 0, minimum, minimum],
    ]]], dtype=torch.bfloat16)
    torch.testing.assert_close(bias, expected, atol=0, rtol=0)
    assert rows.tolist() == [[[[True], [False], [True]]]]
