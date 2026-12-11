# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent checkpoint inventory and live owner contracts for Puzzle."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral
from eager_ssm_kernels import eager_torch_ssm_kernels
from torch import nn
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.nemotron_h_puzzle import NemotronHPuzzleQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.nemotron_h_puzzle import NemotronHPuzzleConfig, NemotronHPuzzleForCausalLM
from tests.port_assets import read_port_json
from tests.test_nemotron_h_puzzle_local_port import TOKENS, tiny_config


PORT = Path(__file__).parents[2] / "gptqmodel/models/ports/nemotron_h_puzzle"
EXPECTED_PLAN = {
    "layers": ["model.layers"],
    "blocks": [
        ["norm:!"],
        ["mixer.q", "mixer.k", "mixer.v", "mixer.in_proj",
         "mixer.A_log:!", "mixer.D:!", "mixer.dt_bias:!"],
        ["mixer.out", "mixer.out_proj"],
        ["mixer.conv1d:!"],
        ["mixer.norm:!"],
        ["mixer.router:!"],
        ["mixer.fc1_latent_proj"],
        ["mixer.experts.{expert_index}.up"],
        ["mixer.experts.{expert_index}.down"],
        ["mixer.fc2_latent_proj"],
        ["mixer.shared_experts.up"],
        ["mixer.shared_experts.down"],
    ],
}


def _varied_model(config=None, dtype=torch.float32, *, seed=271):
    torch.manual_seed(seed)
    model = NemotronHPuzzleForCausalLM(config or tiny_config()).to(dtype).eval()
    for layer in model.model.layers:
        if layer.block_type == "moe":
            layer.mixer.router.e_score_correction_bias = layer.mixer.router.e_score_correction_bias.float()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm_f.weight"):
                parameter.copy_(torch.linspace(0.65, 1.35, parameter.numel()).reshape_as(parameter))
            elif name.endswith("A_log"):
                parameter.copy_(torch.linspace(-0.5, 0.5, parameter.numel()))
            elif name.endswith("dt_bias"):
                parameter.copy_(torch.linspace(-2.0, -0.7, parameter.numel()))
            elif name.endswith("D"):
                parameter.copy_(torch.linspace(0.5, 1.2, parameter.numel()))
            else:
                parameter.uniform_(-0.22, 0.22)
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.copy_(torch.linspace(-0.09, 0.12, buffer.numel()))
    return model


def small_config(**kwargs):
    values = {"vocab_size": 32, "hidden_size": 16, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
                  "mamba_num_heads": 4, "mamba_head_dim": 4, "mamba_n_groups": 2, "ssm_state_size": 3, "mamba_chunk_size": 4,
                  "n_routed_experts": 4, "n_group": 1, "topk_group": 1, "moe_latent_size": 8,
                  "moe_shared_expert_intermediate_size": 12, "num_experts_per_tok": 1, "moe_intermediate_size": 12,
                  "block_configs": [{"block_type": "mamba"}, {"block_type": "attention"},
                                 {"block_type": "moe", "moe_intermediate_size": 12, "num_experts_per_tok": 1},
                                 {"block_type": "moe", "moe_intermediate_size": 20, "num_experts_per_tok": 2}]}
    values.update(kwargs)
    return NemotronHPuzzleConfig(**values)


def test_puzzle_is_not_the_native_homogeneous_architecture():
    assert "nemotron_h" in CONFIG_MAPPING_NAMES
    assert "nemotron_h" in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    assert "nemotron_h_puzzle" not in CONFIG_MAPPING_NAMES
    assert "nemotron_h_puzzle" not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    assert MODEL_MAP["nemotron_h_puzzle"] is NemotronHPuzzleQModel
    assert NemotronHPuzzleQModel.require_trust_remote_code is False
    assert NemotronHPuzzleQModel.require_monkeypatch is False
    assert NemotronHPuzzleQModel.require_pkgs == []
    with torch.device("meta"):
        assert type(NemotronHPuzzleQModel.loader.from_config(small_config())) is NemotronHPuzzleForCausalLM


def _released_checkpoint_key(name):
    """Map a canonical runtime tensor name to the released Puzzle checkpoint spelling."""
    from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    name = name.replace("model.final_layernorm.", "model.norm_f.")
    name = default_checkpoint_leaf(default_checkpoint_attention_key(name))
    parts = name.split(".")
    if "mixer" in parts:
        index = parts.index("mixer") + 1
        if index < len(parts):
            parts[index] = {
                "q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj",
                "up": "up_proj", "down": "down_proj", "router": "gate",
            }.get(parts[index], parts[index])
            name = ".".join(parts)
    return name


def test_pinned_full_released_decoder_inventory_and_shapes():
    source = read_port_json(PORT / "checkpoint_shapes.json")
    assert source["revision"] == "8fe5546888e9bd03fdbf52d808adebdfca901b52"
    assert len(source["header_sha256"]) == 32
    shapes = source["shapes"]
    assert len(shapes) == 42683
    mtp = {k: v for k, v in shapes.items() if k.startswith("mtp.")}
    assert len(mtp) == 1040
    assert NemotronHPuzzleQModel.out_of_model_tensors == {"prefixes": ["mtp"]}
    config = NemotronHPuzzleConfig.from_dict(read_port_json(PORT / "checkpoint_config.json"))
    with torch.device("meta"):
        model = NemotronHPuzzleForCausalLM(config)
    actual = {_released_checkpoint_key(k): list(v.shape) for k, v in model.state_dict().items()}
    assert actual == {k: v for k, v in shapes.items() if not k.startswith("mtp.")}
    assert len(actual) == 41643
    assert len(model.model.layers) == 88
    assert [layer.block_type for layer in model.model.layers].count("mamba") == 40
    assert [layer.block_type for layer in model.model.layers].count("moe") == 40
    assert [layer.block_type for layer in model.model.layers].count("attention") == 8
    _assert_all_owners(model)


def _assert_all_owners(model):
    wrapped = NemotronHPuzzleQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapped.module_plan()
    for layer in model.model.layers:
        for key in layer.state_dict():
            direct = key in ("mixer.A_log", "mixer.D", "mixer.dt_bias")
            owner = key if direct else key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, owner
            if direct or owner in ("norm", "mixer.norm", "mixer.conv1d", "mixer.router"):
                assert not spec.quantize, owner
            else:
                assert spec.quantize, owner
                assert isinstance(layer.get_submodule(owner), nn.Linear), owner
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                assert plan.find(name).quantize, name
    assert plan.find("mixer.not_a_projection") is None
    assert plan.find("mixer.experts.not_an_index.up") is None
    assert plan.find("mixer.q.unlisted") is None
    for path in ("mixer.experts.0.up", "mixer.shared_experts.up"):
        assert "nosrc" in plan.find(path).flags
    assert plan.is_expert("mixer.experts.3.up")
    assert not plan.is_expert("mixer.shared_experts.up")


@pytest.mark.parametrize(
    "device,kv_heads,latent,bias", [("meta", 1, None, False), ("cpu", 2, 8, True), ("meta", 4, 8, False)]
)
def test_real_heterogeneous_live_owners(device, kv_heads, latent, bias):
    config = small_config(num_key_value_heads=kv_heads, moe_latent_size=latent, attention_bias=bias, mlp_bias=bias,
                          use_bias=bias)
    with torch.device(device):
        model = NemotronHPuzzleForCausalLM(config)
    assert model.model.layers[2].mixer.experts[0].up.out_features == 12
    assert model.model.layers[3].mixer.experts[0].up.out_features == 20
    assert model.model.layers[2].mixer.router.config.num_experts_per_tok == 1
    assert model.model.layers[3].mixer.router.config.num_experts_per_tok == 2
    _assert_all_owners(model)


def test_explicit_plan_and_fusion_policy():
    tree = NemotronHPuzzleQModel._resolve_effective_module_tree(SimpleNamespace(), SimpleNamespace(method="gptq"))
    assert NemotronHPuzzleQModel.extract_layers_node() == EXPECTED_PLAN["layers"]
    assert NemotronHPuzzleQModel.build_layer_modules(tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]
    plan = ModulePlan.from_tree(tree)
    assert plan.find("mixer.router") is not None
    assert NemotronHPuzzleQModel.fusable is None
    with pytest.raises(ValueError):
        require_fusable_config(NemotronHPuzzleQModel, "nemotron_h_puzzle")


@pytest.mark.parametrize("changes,reason", [
    ({"block_configs": []}, "at least one"),
    ({"block_configs": [{"block_type": "not-puzzle"}]}, "block_configs"),
    ({"block_configs": [{"block_type": "moe", "num_experts_per_tok": -1}]}, "positive integer"),
    ({"block_configs": [{"block_type": "moe", "unreviewed": 7}]}, "Unknown Puzzle"),
    ({"mtp_block_configs": [{"block_type": "mamba"}]}, "MTP"),
    ({"num_key_value_heads": 3}, "divisible"),
    ({"mamba_n_groups": 3}, "divisible"),
    ({"n_routed_experts": 3, "n_group": 2}, "routing"),
    ({"topk_group": 2}, "topk_group"),
])
def test_invalid_config_rejected_and_valid_retry(changes, reason):
    with pytest.raises((ValueError, AttributeError), match=reason):
        small_config(**changes)
    assert NemotronHPuzzleForCausalLM(small_config()).model.layers[2].block_type == "moe"


@pytest.mark.parametrize("overrides", [
    {},
    {"moe_latent_size": None, "num_key_value_heads": 4},
    {"mamba_n_groups": 1, "mlp_bias": True, "attention_bias": True},
])
def test_awq_scale_folds_preserve_mamba_attention_and_moe_block_outputs(overrides):
    model = _varied_model(tiny_config(**overrides))
    tree = NemotronHPuzzleQModel.module_tree

    def forward():
        with eager_torch_ssm_kernels():
            return model(input_ids=TOKENS[:1], use_cache=False).logits

    seen = set()
    for layer in model.model.layers:
        with NemotronHPuzzleQModel._module_tree_context(tree):
            checked = assert_awq_folds_neutral(NemotronHPuzzleQModel, model, layer, forward, tree=tree)
        groups = {source: (targets, consumers) for source, targets, consumers in checked}
        seen.add(layer.block_type)
        # Only the block norm feeds a mixer projection directly.
        assert set(groups) == {"norm"}
        targets, consumers = groups["norm"]
        if layer.block_type == "mamba":
            # out_proj reads the gated-norm SSM output.
            assert (targets, consumers) == (["mixer.in_proj"], [])
        elif layer.block_type == "attention":
            assert (targets, consumers) == (["mixer.q", "mixer.k", "mixer.v"], [])
        elif model.config.moe_latent_size is not None:
            # Routed experts read the latent projection, not the norm.
            assert (targets, consumers) == (["mixer.fc1_latent_proj", "mixer.shared_experts.up"], ["mixer.router"])
        else:
            routed = [f"mixer.experts.{i}.up" for i in range(4)]
            assert (targets, consumers) == (routed + ["mixer.shared_experts.up"], ["mixer.router"])
    assert seen == {"mamba", "attention", "moe"}
