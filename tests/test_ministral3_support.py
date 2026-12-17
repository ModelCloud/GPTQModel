from types import SimpleNamespace

from gptqmodel.models import auto
from gptqmodel.models.definitions.ministral3 import Ministral3GPTQ
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING


def test_ministral3_model_type_selects_definition(tmp_path):
    CONFIG_MAPPING["ministral3"]().save_pretrained(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is Ministral3GPTQ


def test_ministral3_module_tree_matches_text_only_layout():
    layer_modules = Ministral3GPTQ.simple_layer_modules(
        model_config=SimpleNamespace(),
        quantize_config=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    assert Ministral3GPTQ.module_tree[:3] == ["model", "layers", "#"]
    assert "self_attn.q" in flat_modules
    assert "self_attn.k" in flat_modules
    assert "self_attn.v" in flat_modules
    assert "self_attn.out" in flat_modules
    assert "mlp.gate" in flat_modules
    assert "mlp.up" in flat_modules
    assert "mlp.down" in flat_modules

