# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Real tiny CPU models qualify inferred AWQ folds, not just path resolution."""

from types import SimpleNamespace

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from test_awq_scaling_groups import _foldable_groups, _tiny_config
from torch import nn
from transformers import AutoConfig

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.cohere_compass.configuration_cohere_compass import (
    CohereCompassTextConfig,
)
from gptqmodel.models.ports.native.cohere_compass.modeling_cohere_compass import CohereCompassDecoderLayer
from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nTextConfig
from gptqmodel.models.ports.native.gemma3n.modeling_gemma3n import Gemma3nTextDecoderLayer
from gptqmodel.quantization.awq.fold_rules import FALLBACK, RAISE, check_layer, check_replay
from gptqmodel.quantization.awq.quantize.scale import apply_scale
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


def _runtime(plan, name):
    """Resolve a published Hugging Face leaf through the loader rename table."""

    candidates = [canonicalize_checkpoint_key(name)]
    parts = name.split(".")
    leaf = parts[-1]
    if leaf.endswith("_proj"):
        candidates.append(".".join(parts[:-1] + [leaf[:-5]]))
    if leaf in {"fc_in", "fc_out"}:
        candidates.append(".".join(parts[:-1] + [{"fc_in": "up", "fc_out": "down"}[leaf]]))
    for candidate in candidates:
        if plan.find(candidate) is not None:
            return candidate
    return name


def _text_output(model, ids):
    with eager_torch_ssm_kernels():
        output = model(ids, use_cache=False)
    return output.logits if hasattr(output, "logits") else output.last_hidden_state


@pytest.fixture(scope="module", params=[
    pytest.param(("granitemoe_swa", {"shared_intermediate_size": 16}), id="granite-shared"),
    pytest.param(("granitemoe_swa", {"shared_intermediate_size": 0}), id="granite-no-shared"),
    pytest.param(("hunyuan_v1_moe", {"expert_hidden_dim": 64}), id="hunyuan-nested-router"),
    pytest.param(("falcon_mamba", {"hidden_size": 8, "intermediate_size": 16, "state_size": 4, "time_step_rank": 8}), id="falcon-ssm-width-collision"),
    pytest.param(("axk2", {}), id="axk2-concatenated-query"),
    pytest.param(("glm_moe_dsa", {}), id="glm-dsa-indexer"),
    pytest.param(("inkling_mm_model", {}), id="inkling-native-shared-experts"),
    pytest.param(("longcat_flash", {"n_routed_experts": 4, "zero_expert_num": 0, "expert_ffn_hidden_size": 8, "num_experts_per_tok": 2}), id="longcat-dual-residual"),
])
def case(request):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        family, overrides = request.param
        config = _tiny_config(family) if family != "inkling_mm_model" else AutoConfig.for_model(
            "inkling_text", vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, head_dim=8, max_position_embeddings=64,
            swa_num_attention_heads=4, swa_num_key_value_heads=4, swa_head_dim=8, d_rel=2, rel_extent=16,
            n_routed_experts=4, n_shared_experts=2, moe_intermediate_size=16, num_experts_per_tok=2,
            mlp_layer_types=["dense", "sparse"], layer_types=["full_attention", "hybrid_sliding"],
        )
        for name, value in overrides.items():
            setattr(config, name, value)
        config._attn_implementation = "eager"
        definition = MODEL_MAP[family]
        # Build the vendored runtime the definition describes. The stock
        # Transformers classes still use released leaf names (`q_proj`,
        # `gate_proj`), which the canonical tree cannot fold or compensate.
        if family == "inkling_mm_model":
            from gptqmodel.models.ports.native.inkling.configuration_inkling import InklingConfig

            text_config = dict(config.to_dict())
            text_config["model_type"] = "inkling_text"
            vendored = InklingConfig.from_dict({
                "model_type": "inkling_mm_model",
                "text_config": text_config,
                "vision_config": {"patch_size": 4, "temporal_patch_size": 2, "n_layers": 1},
                "audio_config": {"n_mel_bins": 4, "mel_vocab_size": 8},
            })
        else:
            from gptqmodel.models.ports.native.auto import CONFIG_MAPPING

            vendored = CONFIG_MAPPING[family].from_dict(config.to_dict())
        vendored._attn_implementation = config._attn_implementation
        model = definition.loader.from_config(vendored)
        model = model.eval()
        _convert_model_with_defuser(definition, model, cleanup_original=False)
        wrapper = definition.__new__(definition)
        nn.Module.__init__(wrapper)
        wrapper.__dict__["model"] = model
        tree = definition._resolve_effective_module_tree(model, None)
        wrapper.__dict__["effective_module_tree"] = tree
        wrapper.__dict__["module_tree"] = tree
        layers = model.get_submodule(definition.extract_layers_node()[0])
        try:
            yield SimpleNamespace(family=family, config=config, model=model, wrapper=wrapper, layers=layers, plan=ModulePlan.from_tree(tree))
        finally:
            torch.set_num_threads(previous_threads)


def _capture(model, layer, ids):
    return _capture_forward(layer, lambda: _text_output(model, ids))


def _capture_forward(layer, forward):
    features = {}
    handles = []

    def record(name):
        def hook(module, args, kwargs):
            value = args[0] if args else kwargs.get("hidden_states")
            if isinstance(value, torch.Tensor):
                features[name] = value.detach().clone()
        return hook

    try:
        for name, module in layer.named_modules():
            handles.append(module.register_forward_pre_hook(record(name), with_kwargs=True))
        with torch.inference_mode():
            reference = forward().clone()
    finally:
        for handle in handles:
            handle.remove()
    return reference, features


def test_real_model_weight_owners_are_declared(case):
    declared = {name.split(":", 1)[0] for block in case.wrapper.simple_layer_modules(case.model.config, None) for name in block}
    for layer in case.layers:
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0]
            runtime = _runtime(case.plan, owner)
            spec = case.plan.find(runtime)
            assert spec is not None, (case.family, name)
            if spec.quantize:
                assert runtime in declared or spec.template in declared, (case.family, name)
            else:
                assert set(spec.flags) & {"!", "?"}, (case.family, name)


@pytest.mark.parametrize("family,paths", [
    ("moss", ["self_attn.out_proj", "mlp.fc_in"]),
    ("gemma3n", ["input_layernorm", "self_attn.v_proj", "post_feedforward_layernorm", "per_layer_input_gate"]),
    ("gemma3n_text", ["input_layernorm", "self_attn.v_proj", "post_feedforward_layernorm", "per_layer_input_gate"]),
    ("axk2", ["self_attn.indexer.weights_proj", "self_attn.q_a_proj", "self_attn.kv_b_proj"]),
    ("falcon_mamba", ["mixer.in_proj", "mixer.x_proj"]),
    ("longcat_flash", ["self_attn.0.o_proj", "mlps.0.down_proj"]),
    ("glm_moe_dsa", ["input_layernorm", "self_attn.indexer.wk", "self_attn.kv_b_proj"]),
    ("qwen", ["mlp.up"]),
    ("inkling_mm_model", ["post_attention_layernorm"]),
])
def test_nonlinear_and_residual_boundaries_are_not_fold_sources(family, paths):
    plan = ModulePlan.from_tree(MODEL_MAP[family].module_tree)
    for path in paths:
        assert "nosrc" in plan.find(_runtime(plan, path)).flags


@pytest.mark.parametrize("family,expected", [
    ("internlm2", [["self_attn.fused_qkv"], ["self_attn.out"]]),
    ("minicpm", [["self_attn.q", "self_attn.k", "self_attn.v"], ["self_attn.out"], ["mlp.gate", "mlp.up"], ["mlp.down"]]),
])
def test_parallel_projections_are_not_declared_as_sequential(family, expected):
    blocks = MODEL_MAP[family].simple_layer_modules(None, None)
    for block in expected:
        assert block in blocks


def test_every_inferred_fold_preserves_full_text_outputs(case):
    ids = torch.randint(2, case.config.vocab_size, (1, 8))
    checked = 0
    for layer in case.layers:
        reference, features = _capture(case.model, layer, ids)
        nodes = case.wrapper.awq_get_modules_for_scaling(layer, features, {})
        assert all(verdict.kind != RAISE for verdict in check_layer(layer, nodes))
        if case.family == "axk2":
            sources = {get_op_name(layer, node["prev_op"]) for node in _foldable_groups(layer, nodes)}
            assert not sources & {
                "input_layernorm.norm", "post_attention_layernorm.norm", "self_attn.indexer.weights_proj",
            }
        checked += _assert_fold_preservation(layer, nodes, reference, lambda: _text_output(case.model, ids))
    assert checked


def _assert_fold_preservation(layer, nodes, reference, forward):
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    checked = 0
    for node in _foldable_groups(layer, nodes):
        source = get_op_name(layer, node["prev_op"])
        targets = [get_op_name(layer, module) for module in node["layers"]]
        consumers = node.get("_scale_consumers") or []
        scales = torch.linspace(0.55, 1.45, node["inp"].shape[-1])
        try:
            apply_scale(layer, [(source, targets, scales, None)], consumer_map={source: consumers})
            with torch.inference_mode():
                actual = forward()
            relative_error = (actual - reference).norm() / reference.norm()
            assert relative_error < 1e-5, (source, targets, relative_error.item())
            checked += 1
        finally:
            layer.load_state_dict(snapshot)
    return checked


@pytest.mark.parametrize("latent", [None, 8])
def test_nemotron_h_puzzle_expert_folds_preserve_decoder_output(latent):
    from tests.test_nemotron_h_puzzle_local_port import TOKENS, tiny_config, varied_model

    definition = MODEL_MAP["nemotron_h_puzzle"]
    model = varied_model(tiny_config(
        moe_latent_size=latent,
        block_configs=[{"block_type": "moe", "moe_intermediate_size": 12, "num_experts_per_tok": 2}],
    ))
    layer = model.model.layers[0]
    wrapper = definition.__new__(definition)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    tree = definition._resolve_effective_module_tree(model, None)
    wrapper.effective_module_tree = wrapper.module_tree = tree
    plan = ModulePlan.from_tree(tree)

    routed = {f"mixer.experts.{i}.up" for i in range(len(layer.mixer.experts))}
    shared = "mixer.shared_experts.up"
    for path in routed | {shared}:
        spec = plan.find(path)
        assert spec.quantize and "nosrc" in spec.flags, path

    reference, features = _capture(model, layer, TOKENS)
    # AWQ does not capture projection inputs for absent latent projections.
    for name, module in layer.named_modules():
        if isinstance(module, nn.Identity):
            features.pop(name, None)
    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
    assert all(verdict.kind != RAISE for verdict in check_layer(layer, nodes))
    groups = _foldable_groups(layer, nodes)
    expected_targets = (routed if latent is None else {"mixer.fc1_latent_proj"}) | {shared}
    assert [
        (get_op_name(layer, node["prev_op"]), {get_op_name(layer, target) for target in node["layers"]})
        for node in groups
    ] == [("norm", expected_targets)]
    assert _assert_fold_preservation(layer, nodes, reference, lambda: _text_output(model, TOKENS)) == 1


@pytest.mark.parametrize("family,kv_heads", [("cohere_compass", 4), ("cohere_compass", 2), ("gemma3n_text", 2)])
def test_native_branched_decoders(family, kv_heads):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        config = _tiny_config("gemma3n_text") if family == "gemma3n_text" else CohereCompassTextConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=kv_heads, vocab_size=128, eos_token_id=2, layer_types=["full_attention"],
        )
        config._attn_implementation = "eager"
        positions = (torch.ones(1, 8, 8), torch.zeros(1, 8, 8))
        if family == "gemma3n_text":
            config = Gemma3nTextConfig.from_dict(config.to_dict())
            config.num_kv_shared_layers = 0
            config._attn_implementation = "eager"
            layer = Gemma3nTextDecoderLayer(config, 0).eval()
            hidden = torch.randn(config.altup_num_inputs, 1, 8, 32)
            per_layer = torch.randn(1, 8, config.hidden_size_per_layer_input)

            def forward():
                return layer(hidden, position_embeddings=positions, per_layer_input=per_layer, shared_kv_states={})
        else:
            layer = CohereCompassDecoderLayer(config, 0).eval()
            hidden = torch.randn(1, 8, 32)

            def forward():
                return layer(hidden, position_embeddings=positions)

        definition = MODEL_MAP[family]
        wrapper = definition.__new__(definition)
        nn.Module.__init__(wrapper)
        wrapper.__dict__["model"] = SimpleNamespace(config=config)
        wrapper.__dict__["effective_module_tree"] = definition.module_tree
        wrapper.__dict__["module_tree"] = definition.module_tree
        plan = ModulePlan.from_tree(definition.module_tree)
        for name in layer.state_dict():
            assert plan.find(_runtime(plan, name.rsplit(".", 1)[0])) is not None, name
        reference, features = _capture_forward(layer, forward)
        nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
        assert all(verdict.kind != RAISE for verdict in check_layer(layer, nodes))
        assert _assert_fold_preservation(layer, nodes, reference, forward)
        if family == "cohere_compass":
            node = next(node for node in nodes if node["prev_op"] is layer.input_layernorm)
            assert layer.mlp.gate in node["layers"]
            verdict, _ = check_replay(layer, node["prev_op"], node["layers"], node["inp"], node["module2inspect"], node.get("_scale_consumers"))
            assert verdict.kind == FALLBACK and "replay boundary" in verdict.reason


def test_cross_branch_groups_reject_incomplete_replay(case):
    if case.family != "granitemoe_swa" or not case.model.config.shared_intermediate_size:
        return
    layer = case.layers[0]
    _, features = _capture(case.model, layer, torch.ones((1, 8), dtype=torch.long))
    nodes = case.wrapper.awq_get_modules_for_scaling(layer, features, {})
    node = next(node for node in nodes if node["prev_op"] is layer.post_attention_layernorm)
    assert layer.shared_experts.input_linear in node["layers"]
    verdict, _ = check_replay(
        layer, node["prev_op"], node["layers"], node["inp"], node["module2inspect"], node.get("_scale_consumers"),
    )
    assert verdict.kind == FALLBACK and "shared_experts.input_linear" in verdict.reason
