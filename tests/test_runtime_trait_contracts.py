# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime behavior follows declared traits even through aliases and opaque wrappers."""

import ast
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM, LlamaForSequenceClassification
from gptqmodel.models.ports.runtime.loss import ForSequenceClassificationLoss
from gptqmodel_torch.execution_traits import Objective, model_execution_traits
from gptqmodel_torch.llama import _Attn
from gptqmodel_torch.projection_traits import ProjectionTraits


def _config():
    return LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=None)


def test_renamed_classifier_preserves_labeled_objective():
    class Renamed(LlamaForSequenceClassification):
        pass

    model = Renamed(_config()).eval()
    assert model_execution_traits(model).objective is Objective.SEQUENCE_CLASSIFICATION
    assert model.loss_function is ForSequenceClassificationLoss
    labels = torch.tensor([1])
    result = model(input_ids=torch.tensor([[3, 4]]), labels=labels)
    torch.testing.assert_close(result.loss, torch.nn.functional.cross_entropy(result.logits, labels))


@torch.inference_mode()
def test_wrapping_forward_keeps_last_row_projection():
    model = LlamaForCausalLM(_config()).eval()
    ids = torch.tensor([[2, 3, 4, 5]])
    expected = model.generate(ids, max_new_tokens=2, do_sample=False)
    original = model.forward
    rows = []

    def wrapped(*args, **kwargs):
        return original(*args, **kwargs)

    model.forward = wrapped
    model.lm_head.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[-2]))
    actual = model.generate(ids, max_new_tokens=2, do_sample=False)
    torch.testing.assert_close(actual, expected)
    assert rows == [1, 1]


@pytest.mark.parametrize("alias", ["qwen2", "qwen3", "custom"])
def test_mixed_projection_layout_overrides_checkpoint_defaults(alias):
    config = {"hidden_size": 16, "layers_hidden": 2, "model_type": alias, "projection_traits": [
        ProjectionTraits(qkv_bias=False, output_bias=True, per_head_qk_norm=True),
        ProjectionTraits(qkv_bias=True, output_bias=False, per_head_qk_norm=False),
    ]}
    first, second = [_Attn(config, i, 2, 1, 8, None) for i in range(2)]
    assert first.q.bias is None and first.out.bias is not None and first.per_head_qk_norm
    assert second.q.bias is not None and second.out.bias is None and not second.per_head_qk_norm
    config["projection_traits"].pop()
    with pytest.raises(ValueError, match="one projection layout"):
        _Attn(config, 0, 2, 1, 8, None)


def test_shared_execution_avoids_identity_and_signature_probes():
    root = Path(__file__).resolve().parents[1]
    runtime = root / "gptqmodel/models/ports/runtime"
    for path, names in (
        (runtime / "model_base.py", {"__init__", "_init_weights", "can_generate", "loss_function"}),
        (runtime / "generation_mixin.py", {"_supports_logits_to_keep", "_supports_mm_encoder_outputs"}),
        (runtime / "moe.py", {"use_experts_implementation"}),
        (root / "gptqmodel_torch/llama.py", {"__init__", "packed_linear"}),
    ):
        tree = ast.parse(path.read_text())
        methods = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in names]
        assert {f.name for f in methods} == names
        for method in methods:
            for node in ast.walk(method):
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    assert node.attr not in {"__module__", "__name__", "signature"}, (path, node.lineno)
                if isinstance(node, ast.Constant):
                    assert node.value != "model_type", (path, node.lineno)
