from types import SimpleNamespace

from gptqmodel.models import auto
from gptqmodel.models.definitions.hy_v3 import HYV3QModel
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING


def test_hy_v3_model_type_selects_definition(tmp_path):
    CONFIG_MAPPING["hy_v3"]().save_pretrained(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is HYV3QModel


def test_hy_v3_module_tree_expands_dense_and_sparse_moe_paths():
    layer_modules = HYV3QModel.simple_layer_modules(
        model_config=SimpleNamespace(num_experts=3),
        quantize_config=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}
    first_expert_block = next(i for i, block in enumerate(layer_modules) if "mlp.experts.0.gate" in block)
    shared_block = next(i for i, block in enumerate(layer_modules) if "mlp.shared_experts.gate" in block)

    assert HYV3QModel.layer_modules_strict is False
    assert HYV3QModel.dynamic_expert_index == "num_experts"
    assert "self_attn.q" in flat_modules
    assert "self_attn.k" in flat_modules
    assert "self_attn.v" in flat_modules
    assert "self_attn.out" in flat_modules
    assert "self_attn.q_norm" not in flat_modules
    assert "self_attn.k_norm" not in flat_modules
    assert "mlp.gate" in flat_modules
    assert "mlp.up" in flat_modules
    assert "mlp.down" in flat_modules
    assert "mlp.shared_experts.down" in flat_modules
    assert "mlp.experts.0.gate" in flat_modules
    assert "mlp.experts.1.up" in flat_modules
    assert "mlp.experts.2.down" in flat_modules
    assert "mlp.router" not in flat_modules
    assert "mlp.e_score_correction_bias" not in flat_modules
    assert first_expert_block < shared_block
