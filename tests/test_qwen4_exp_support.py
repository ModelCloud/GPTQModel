# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from datashoal import SafeTensors
from eager_ssm_kernels import eager_torch_ssm_kernels
from torch import nn

import gptqmodel.utils.model as model_utils
from gptqmodel.models import auto
from gptqmodel.models.definitions.qwen4_exp import Qwen4ExpQModel, Qwen4ExpTextQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel.weight_loader import Placement, Target
from gptqmodel.weight_loader.source import CheckpointSource


@pytest.fixture(autouse=True)
def _pin_eager_torch_ssm_kernels():
    """Run this module's CPU forwards on the Torch SSM/DeltaNet reference.

    ``transformers`` binds ``causal_conv1d``/``mamba_ssm``/``fla`` at import time
    when the distribution is installed, and those implementations are CUDA-only.
    The invariants here feed CPU tensors, so pin the reference kept on
    ``__wrapped__`` (upstream precedent #5537) instead of failing on the device.
    """

    with eager_torch_ssm_kernels():
        yield

def _outer_config(num_experts=3):
    return SimpleNamespace(text_config=SimpleNamespace(num_experts=num_experts))


class _TinyNoPlacementModel(nn.Module):
    _no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        layer = self.model.language_model.layers[1]
        layer.proj = nn.Linear(4, 4)
        layer.ple = nn.Module()
        layer.ple.ple_embedding = nn.Module()
        layer.ple.ple_embedding.ngram_embedding = nn.Embedding(8, 4)
        layer.ple.key_proj = nn.Linear(4, 4)


def test_qwen4_exp_model_type_selects_definition(tmp_path):
    CONFIG_MAPPING["qwen4_exp"]().save(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is Qwen4ExpQModel


def test_qwen4_exp_text_model_type_selects_standalone_definition(tmp_path):
    CONFIG_MAPPING["qwen4_exp_text"]().save(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is Qwen4ExpTextQModel


def test_qwen4_exp_quantized_load_keeps_ple_embedding_on_cpu():
    model = _TinyNoPlacementModel()
    layer_name = "model.language_model.layers.1"
    embedding_name = f"{layer_name}.ple.ple_embedding.ngram_embedding"

    device_map = model_utils.apply_no_placement(model, {layer_name: Target.parse("cuda:1")})

    assert layer_name not in device_map
    assert device_map[f"{layer_name}.proj"] == Target.parse("cuda:1")
    assert device_map[f"{layer_name}.ple.key_proj"] == Target.parse("cuda:1")
    assert device_map[embedding_name] == Target.parse("cpu")
    assert not any(
        embedding_name.startswith(f"{name}.")
        for name in device_map
        if name != embedding_name
    )


def test_qwen4_exp_dispatch_does_not_move_cpu_ple_under_gpu_parent(monkeypatch):

    model = _TinyNoPlacementModel()
    layer_name = "model.language_model.layers.1"
    embedding_name = f"{layer_name}.ple.ple_embedding.ngram_embedding"
    device_map = {layer_name: "cuda:1", embedding_name: "cpu"}
    added_hooks = []

    monkeypatch.setattr(model_utils, "find_tied_parameters", lambda model: [])
    monkeypatch.setattr(model_utils, "retie_parameters", lambda model, tied: None)
    monkeypatch.setattr(
        model_utils,
        "cpu_offload_with_hook",
        lambda *args, **kwargs: pytest.fail("no-placement PLE must remain resident on CPU"),
    )
    monkeypatch.setattr(
        model_utils,
        "add_hook_to_module",
        lambda module, hook: added_hooks.append((module, hook)),
    )

    model_utils.simple_dispatch_model(model, Placement(device_map))

    assert len(added_hooks) == 1
    assert added_hooks[0][0] is model.model.language_model.layers[1]
    assert added_hooks[0][1].place_submodules is False


def test_qwen4_exp_module_tree_quantizes_selected_attention_and_mlp_linears():
    modules = Qwen4ExpQModel.simple_layer_modules(
        _outer_config(),
        SimpleNamespace(dynamic=None),
    )
    flat = {name for block in modules for name in block}
    captured = {
        name
        for block in Qwen4ExpQModel.full_layer_modules(
            _outer_config(),
            include_capture_only=True,
        )
        for name in block
    }

    assert Qwen4ExpQModel.extract_layers_node() == ["model.language_model.layers"]
    assert Qwen4ExpQModel.pre_lm_head_norm_module == "model.language_model.hyper_connection_mixer"
    assert Qwen4ExpQModel.out_of_model_tensors == {"prefixes": ["mtp"]}
    assert Qwen4ExpQModel.hf_conversion_model_type_alias == "qwen4_exp_text"

    assert modules[:7] == [
        ["self_attn.q", "self_attn.k", "self_attn.v"],
        ["self_attn.out"],
        ["linear_attn.in_proj_qkv"],
        ["linear_attn.in_proj_z"],
        ["linear_attn.out_proj"],
        ["mlp.shared_expert.gate", "mlp.shared_expert.up"],
        ["mlp.shared_expert.down"],
    ]
    assert len(modules) == 9
    assert flat == {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "mlp.shared_expert.gate",
        "mlp.shared_expert.up",
        "mlp.shared_expert.down",
        "mlp.experts.0.gate",
        "mlp.experts.0.up",
        "mlp.experts.0.down",
        "mlp.experts.1.gate",
        "mlp.experts.1.up",
        "mlp.experts.1.down",
        "mlp.experts.2.gate",
        "mlp.experts.2.up",
        "mlp.experts.2.down",
    }

    for name in (
        "self_attn.indexer.index_qk_proj:!",
        "self_attn.indexer.q_norm:!",
        "linear_attn.conv1d:!",
        "linear_attn.in_proj_b:!",
        "linear_attn.in_proj_a:!",
        "linear_attn.norm:!",
        "mlp.router:!",
        "mlp.shared_expert_gate:!",
    ):
        assert name in captured

    shared = [name for block in modules for name in block if name.startswith("mlp.shared_expert.")]
    assert shared == [
        "mlp.shared_expert.gate",
        "mlp.shared_expert.up",
        "mlp.shared_expert.down",
    ]


def test_qwen4_exp_text_uses_causal_lm_paths_and_same_decoder_tree():
    modules = Qwen4ExpTextQModel.simple_layer_modules(
        _outer_config(),
        SimpleNamespace(dynamic=None),
    )

    assert Qwen4ExpTextQModel.loader.model_class == "gptqmodel.models.ports.native.auto.NativeForCausalLM"
    assert Qwen4ExpTextQModel.require_load_processor is False
    assert Qwen4ExpQModel.module_tree[-1] == Qwen4ExpTextQModel.module_tree[-1]
    assert Qwen4ExpTextQModel.extract_layers_node() == ["model.layers"]
    assert Qwen4ExpTextQModel.pre_lm_head_norm_module == "model.hyper_connection_mixer"
    assert Qwen4ExpTextQModel.rotary_embedding == "model.rotary_emb"
    assert modules[0] == ["self_attn.q", "self_attn.k", "self_attn.v"]
    assert modules[-1][-1] == "mlp.experts.2.down"


def _tiny_qwen4_exp_text_model():
    transformers = pytest.importorskip("transformers")
    config_cls = getattr(transformers, "Qwen4ExpTextConfig", None)
    model_cls = getattr(transformers, "Qwen4ExpForCausalLM", None)
    if config_cls is None or model_cls is None:
        pytest.skip("Installed Transformers does not provide Qwen4Exp")

    config = config_cls(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=3,
        num_experts_per_tok=2,
        max_position_embeddings=32,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=2,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=[],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=4,
        indexer_budget=8,
        indexer_compress_ratio=2,
    )
    return model_cls(config).eval()


def test_qwen4_exp_outer_model_reuses_text_checkpoint_conversion_map():
    transformers = pytest.importorskip("transformers")
    if getattr(transformers, "Qwen4ExpConfig", None) is None:
        pytest.skip("Installed Transformers does not provide Qwen4Exp")

    outer_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_exp"))
    reversed_map = Qwen4ExpQModel.resolve_hf_conversion_map_reversed(target_model=outer_model)

    assert reversed_map is not None
    assert any(
        "ngram_embedding.weight" in converter.source_patterns
        and "ngram_embedding.shard_*.weight" in converter.target_patterns
        for converter in reversed_map
        if hasattr(converter, "source_patterns") and hasattr(converter, "target_patterns")
    )


def test_qwen4_exp_outer_lazy_materialization_loads_ple_shards(tmp_path):
    transformers = pytest.importorskip("transformers")
    config_cls = getattr(transformers, "Qwen4ExpConfig", None)
    model_cls = getattr(transformers, "Qwen4ExpForConditionalGeneration", None)
    if config_cls is None or model_cls is None:
        pytest.skip("Installed Transformers does not provide Qwen4Exp")

    text_config = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32,
        "layer_types": ["qwen_sparse_attention", "linear_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 2,
        "hc_count": 2,
        "hc_lowrank": 8,
        "ple_layer_ids": [2],
        "ple_embed_dim": 16,
        "ple_conv_kernel_size": 2,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 32,
        "make_ngram_vocab_size_divisible_by": 2,
        "split_ngram_parts": 2,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    vision_config = {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 2,
        "spatial_merge_size": 1,
        "temporal_patch_size": 1,
        "out_hidden_size": 32,
        "num_position_embeddings": 16,
    }
    config = config_cls(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    source = model_cls(config).eval()
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    state = dict(source.state_dict())
    expected = state.pop(key)
    for index, part in enumerate(expected.chunk(text_config["split_ngram_parts"], dim=0)):
        state[key.removesuffix(".weight") + f".shard_{index}.weight"] = part.contiguous()
    SafeTensors.save(tmp_path / "model.safetensors", state, metadata={"format": "pt"})

    with torch.device("meta"):
        shell = model_cls(config).eval()
    assert _convert_model_with_defuser(Qwen4ExpQModel, shell, cleanup_original=False)
    # CheckpointSource zero-pads any concat source ending in a declared suffix, params
    # and buffers alike; the suffix must name the n-gram table, a parameter.
    suffixes = Qwen4ExpQModel.lazy_zero_pad_row_suffixes
    assert Qwen4ExpTextQModel.lazy_zero_pad_row_suffixes == suffixes
    assert [name for name, _ in shell.named_parameters() if name.endswith(suffixes)] == [
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ]
    assert not [name for name, _ in shell.named_buffers() if name.endswith(suffixes)]
    turtle = CheckpointSource.load(
        src=str(tmp_path),
        config=shell.config,
        module_tree=Qwen4ExpQModel.module_tree,
        hf_conversion_map_reversed=Qwen4ExpQModel.resolve_hf_conversion_map_reversed(target_model=shell),
        target_model=shell,
        checkpoint_aliases=Qwen4ExpQModel.lazy_checkpoint_aliases,
        zero_pad_row_suffixes=Qwen4ExpQModel.lazy_zero_pad_row_suffixes,
    )
    assert turtle is not None

    layer = shell.model.language_model.layers[1]
    turtle.materialize_submodule(
        target_model=shell,
        target_submodule=layer,
        device=torch.device("cpu"),
        module_path="model.language_model.layers.1",
        show_progress=False,
    )

    actual = layer.ple.ple_embedding.ngram_embedding.weight
    assert actual.device.type == "cpu"
    assert not any(parameter.is_meta for parameter in layer.parameters())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_exp_defuser_preserves_model_type_and_forward():
    model = _tiny_qwen4_exp_text_model()
    input_ids = torch.tensor([[1, 7, 8, 2]])
    original_model_type = model.config.model_type
    packed_experts = model.model.layers[0].mlp.experts
    assert hasattr(packed_experts, "gate_up_proj")

    with torch.inference_mode():
        expected = model(input_ids=input_ids, use_cache=False).logits

    assert _convert_model_with_defuser(Qwen4ExpQModel, model, cleanup_original=False) is True
    experts = model.model.layers[0].mlp.experts

    assert model.config.model_type == original_model_type
    assert not hasattr(experts, "gate_up_proj")
    assert isinstance(experts[0].gate, torch.nn.Linear)
    assert isinstance(experts[0].up, torch.nn.Linear)
    assert isinstance(experts[0].down, torch.nn.Linear)

    with torch.inference_mode():
        actual = model(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
