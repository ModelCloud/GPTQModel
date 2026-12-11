# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""`qwen2_vl_text` / `qwen2_5_vl_text` keep the behavior the composite classes gave them.

Both aliases used to be served by the composite definition, which branched on
``config.model_type`` in every hook. The expected values below are what those
branches returned for the real headless backbones.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.models.auto import MODEL_MAP, check_and_get_model_definition
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.definitions.base_qwen2_vl import BaseQwen2VLGPTQ
from gptqmodel.models.definitions.qwen2_5_vl import Qwen2_5_VLQModel, Qwen2_5_VLTextQModel
from gptqmodel.models.definitions.qwen2_vl import Qwen2VLQModel, Qwen2VLTextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLTextConfig
from gptqmodel.models.ports.native.qwen2_vl.configuration_qwen2_vl import Qwen2VLConfig, Qwen2VLTextConfig
from gptqmodel.quantization import METHOD
from gptqmodel.utils.model import MODALITY


PORTS = Path(__file__).resolve().parents[1] / "fixtures/ports"
TEXT_TREE = ["layers", "#", BaseQwen2VLGPTQ.module_tree[-1]]
COMPOSITE_TREE = BaseQwen2VLGPTQ.module_tree

# (fixture, expected definition). Text configs are the released headless
# checkpoints plus the `text_config` of every pinned composite config.
CONFIGS = [
    ("qwen2_vl/released_config.json", Qwen2VLQModel),
    ("qwen2_vl/released_config.json:text_config", Qwen2VLTextQModel),
    ("qwen2_vl/released_text_config.json", Qwen2VLTextQModel),
    ("native_parity/qwen2_vl.json", Qwen2VLQModel),
    ("native_parity/qwen2_vl.json:text_config", Qwen2VLTextQModel),
    ("qwen2_5_vl/fixtures/qwen3b_config.json", Qwen2_5_VLQModel),
    ("qwen2_5_vl/fixtures/qwen3b_config.json:text_config", Qwen2_5_VLTextQModel),
    ("qwen2_5_vl/fixtures/published_headless_config.json", Qwen2_5_VLTextQModel),
    ("native_parity/qwen2_5_vl.json", Qwen2_5_VLQModel),
    ("native_parity/qwen2_5_vl.json:text_config", Qwen2_5_VLTextQModel),
]
TEXT_DEFINITIONS = [Qwen2VLTextQModel, Qwen2_5_VLTextQModel]
COMPOSITE_CONFIGS = {"qwen2_vl": Qwen2VLConfig, "qwen2_5_vl": Qwen2_5_VLConfig}
TEXT_CONFIGS = {"qwen2_vl_text": Qwen2VLTextConfig, "qwen2_5_vl_text": Qwen2_5_VLTextConfig}


def _payload(spec):
    path, _, key = spec.partition(":")
    payload = json.loads((PORTS / path).read_text())
    payload = payload.get("config", payload)
    if key:
        # The headless config a text extraction of this checkpoint saves.
        composite = COMPOSITE_CONFIGS[payload["model_type"]].from_dict(payload)
        payload = composite.text_config.to_dict()
    return payload


def _text_model(definition):
    model_type = "qwen2_vl_text" if definition is Qwen2VLTextQModel else "qwen2_5_vl_text"
    spec = next(spec for spec, expected in CONFIGS if expected is definition and ":" not in spec)
    config = TEXT_CONFIGS[model_type].from_dict(_payload(spec))
    with torch.device("meta"):
        return definition.loader.from_config(config)


@pytest.mark.parametrize("spec,expected", CONFIGS, ids=[spec for spec, _ in CONFIGS])
def test_config_auto_detection_selects_definition(tmp_path, spec, expected):
    (tmp_path / "config.json").write_text(json.dumps(_payload(spec)))
    definition = check_and_get_model_definition(str(tmp_path))
    assert definition is expected
    assert MODEL_MAP[_payload(spec)["model_type"]] is expected


@pytest.mark.parametrize("definition", TEXT_DEFINITIONS)
def test_text_definition_layout_matches_former_text_branches(definition):
    model = _text_model(definition)
    for method in [None, *METHOD]:
        quantize_config = None if method is None else SimpleNamespace(method=method)
        assert definition._resolve_effective_module_tree(model, quantize_config) == TEXT_TREE
    tree = definition._resolve_effective_module_tree(model, None)
    with definition._module_tree_context(tree):
        assert definition.extract_layers_node() == ["layers"]
    # qwen2_5_vl hard-coded this list; qwen2_vl derived it from the root.
    assert definition.get_base_modules(model) == ["token_embedding", "norm", "rotary_emb"]
    assert ModulePlan.from_tree(tree).to_json() == ModulePlan.from_tree(COMPOSITE_TREE).to_json()
    # The class declaration is never mutated by resolution.
    assert definition.module_tree == TEXT_TREE
    assert definition.module_tree[-1] is not BaseQwen2VLGPTQ.module_tree[-1]


def test_requested_text_trees_keep_their_former_resolution():
    custom = ["layers", "#", {"self_attn": ("q_proj:0",)}]
    composite_shaped = ["model", "language_model", *copy.deepcopy(custom)]
    for requested in (custom, composite_shaped):
        model = SimpleNamespace(gptqmodel_effective_module_tree=copy.deepcopy(requested))
        # qwen2_vl_text always used its fixed headless tree.
        assert Qwen2VLTextQModel._resolve_effective_module_tree(model, None) == TEXT_TREE
        # qwen2_5_vl_text honored the request and rooted a composite-shaped one.
        assert Qwen2_5_VLTextQModel._resolve_effective_module_tree(model, None) == custom


@pytest.mark.parametrize("definition", [Qwen2VLQModel, Qwen2VLTextQModel, Qwen2_5_VLQModel, Qwen2_5_VLTextQModel])
def test_capture_reuse_guard_answer_is_unchanged(definition):
    # Every one of these served a model with an overridden capture hook before
    # the split, so none may become eligible for GPTAQ/FOEM capture reuse.
    looper = ModuleLooper.__new__(ModuleLooper)
    looper.gptq_model = definition.__new__(definition)
    assert looper._model_initial_capture_is_generic() is False


@pytest.mark.parametrize("definition", TEXT_DEFINITIONS)
def test_text_definition_hooks_match_former_text_branches(definition, monkeypatch):
    assert definition.require_load_processor is False
    assert definition.modality == [MODALITY.TEXT]
    assert definition.pre_lm_head_norm_module == "norm"
    assert definition.fusable is definition.__mro__[1].fusable
    assert "_text" not in " ".join(definition.fusable.model_types)
    assert definition.prepare_dataset is BaseQModel.prepare_dataset
    assert definition.pre_quantize_generate_hook_start is BaseQModel.pre_quantize_generate_hook_start
    assert definition.pre_quantize_generate_hook_end is BaseQModel.pre_quantize_generate_hook_end

    wrapper = definition.__new__(definition)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = _text_model(definition)
    # A token-id row takes the plain BaseQModel capture forward.
    sentinel = object()
    monkeypatch.setattr(BaseQModel, "run_input_capture", lambda self, example, use_cache, data_device: sentinel)
    row = {"input_ids": torch.ones(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}
    assert wrapper.run_input_capture(row, use_cache=False, data_device=torch.device("cpu")) is sentinel
    with pytest.raises(NotImplementedError, match="headless"):
        wrapper.generate(input_ids=row["input_ids"])
