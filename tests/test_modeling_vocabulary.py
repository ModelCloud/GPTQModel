# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Enforce MODELING_VOCABULARY.md without importing any model dependencies."""

import ast
from pathlib import Path


def test_attention_module_vocabulary():
    root = Path(__file__).resolve().parents[1]
    models = root / "gptqmodel" / "models"
    definitions = models / "definitions"
    legacy_names = (
        "crossattention",
        "core_attention",
        "attention_input",
        "attention_scale",
        "attention_residual",
        "eager_attention",
        "checkpoint_attention_aliases",
        "layernorm_before_attention",
        "attention_sink_bias",
        "relative_attention_bias",
        "global_relative_attention_bias",
        "relative_attention_bias_layer",
        "attention_residual_gate",
        "self_attention_res_norm",
        "self_attention_res_proj",
        "attention_bias_idxs",
        "attention_biases",
        "attention_gate",
        "attention_conv",
        "attention_norm",
        "attention_layernorm",
        "post_attention_residual",
        "post_attention_residual_scale",
        "pre_attention_layernorm",
        "post_attention_layernorm",
        "post_attention_dropout",
        "post_attention_convolution",
    )
    violations = []
    for directory in (definitions, models / "ports", root / "gptqmodel_torch"):
        for path in directory.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if not any(name in source for name in legacy_names):
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Attribute) and node.attr in legacy_names:
                    violations.append((str(path.relative_to(root)), node.lineno, node.attr))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                    if node.func.attr in {"register_buffer", "register_parameter", "add_module", "register_module"}:
                        key = node.args[0]
                        if isinstance(key, ast.Constant) and key.value in legacy_names:
                            violations.append((str(path.relative_to(root)), key.lineno, key.value))
                if directory == definitions and isinstance(node, ast.Dict):
                    for key in node.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            if key.value.partition(":")[0] in legacy_names:
                                violations.append((str(path.relative_to(root)), key.lineno, key.value))
    assert not violations


def _long_attention_symbols(tree, *, bert_container=False, activation_config=False):
    # The activation schema has a serialized field called "attention".
    schema_fields = set()
    if activation_config:
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef) and cls.name == "ActivationConfig":
                schema_fields.update(
                    item.target for item in cls.body if isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name) and item.target.id == "attention"
                )
                schema_fields.update(item for item in ast.walk(cls) if isinstance(item, ast.Attribute)
                                     and item.attr == "attention" and isinstance(item.value, ast.Name)
                                     and item.value.id == "self")
    for node in ast.walk(tree):
        if node in schema_fields:
            continue
        if isinstance(node, ast.ClassDef):
            if "attention" in node.name.lower():
                yield node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Configuration properties retain the names of their serialized fields.
            if any(isinstance(d, ast.Name) and d.id == "property" or
                   isinstance(d, ast.Attribute) and d.attr in {"setter", "deleter"} for d in node.decorator_list):
                continue
            if "attention" in node.name.lower():
                yield node
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
            if node.value.attr in {"attn", "self_attn", "cross_attn"}:
                for target in node.targets:
                    if isinstance(target, ast.Name) and "attention" in target.id and target.id != "attention":
                        yield target
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            # Catch new nn.Module and nn.Parameter fields without banning config attributes.
            factory = node.value.func
            if isinstance(factory, ast.Attribute) and isinstance(factory.value, ast.Name) and factory.value.id == "nn":
                for target in node.targets:
                    if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                            and target.value.id == "self" and "attention" in target.attr and target.attr != "attention"):
                        yield target
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # A dropout config value is public, but a callable is a model object.
            if node.func.attr == "attention_dropout":
                yield node
        elif isinstance(node, (ast.Name, ast.arg, ast.Attribute)):
            if isinstance(node, ast.Attribute):
                if node.attr == "attention" and not bert_container and (
                    isinstance(node.value, ast.Name) and node.value.id == "self"
                    or isinstance(node.value, ast.Attribute) and node.value.attr in {"self_attn", "cross_attn"}
                ):
                    yield node
                if not isinstance(node.ctx, ast.Store):
                    continue
                name = node.attr
            else:
                name = node.arg if isinstance(node, ast.arg) else node.id
            if name in {"attention_class", "attention_cls", "attention_fn", "attention_name", "attention_module"}:
                yield node
            if name in {"attention_sink_positions", "attention_sink_weight_specs", "supports_attention_sink_weight",
                        "_attention_workspace", "_attention_ptrs", "_attention_plan", "_attention_codec"}:
                yield node
            if isinstance(node, ast.Name) and name in {
                "attention_input", "attention_output", "attention_scores", "attention_probs", "attention_weights",
                "attention_proj", "key_for_attention", "value_for_attention", "vision_eager_attention_forward",
                "checkpoint_attention_aliases", "CORE_ATTENTION_CLASSES",
            }:
                yield node
            if name == "attention" and not isinstance(node, ast.Attribute):
                yield node


def test_model_attn_symbols():
    root = Path(__file__).resolve().parents[1]
    violations = []
    package = root / "gptqmodel"
    for directory in (
        package / "models", root / "gptqmodel_torch", package / "looper",
        package / "quantization", package / "nn_modules", package / "utils",
    ):
        for path in directory.rglob("*.py"):
            # The framework integration supplies its own public class and method names.
            if "runtime" in path.relative_to(directory).parts:
                continue
            source = path.read_text(encoding="utf-8")
            if "attention" not in source.lower():
                continue
            bert_container = path.relative_to(directory).as_posix() in {
                "bert.py", "ports/bert_decoders/adapters.py", "ports/bert_decoders/prenorm.py",
                "ports/native/roberta/modeling_roberta.py",
            }
            for node in _long_attention_symbols(
                ast.parse(source), bert_container=bert_container, activation_config=path == package / "quantization/config.py"
            ):
                violations.append((str(path.relative_to(root)), node.lineno, source.splitlines()[node.lineno - 1]))
    assert not violations


def test_attn_symbol_scan_distinguishes_api_fields():
    tree = ast.parse("""
class SampleAttention:
    def get_attention(self, attention_mask):
        attention = self.self_attn
        self.attention_class = type(self.self_attn)
        self.attention = self.self_attn.attention
        self.spatial_attention_pool = nn.Linear(2, 2)
        self.attention_dropout = config.attention_dropout
        first_attention = self.layers[0].self_attn
        attention_output = self.attention_dropout(self.attn_input)
""")
    assert sorted(node.lineno for node in _long_attention_symbols(tree)) == [2, 3, 4, 5, 6, 6, 7, 9, 10, 10]


def test_activation_schema_exception_does_not_allow_long_object_names():
    tree = ast.parse("""
class ActivationConfig:
    attention: object
    def export(self):
        attention = self.attention
        return {"attention": attention}
class Stage:
    def capture(self):
        self.attention = {}
        self.attention_sink_positions = []
""")
    assert sorted(n.lineno for n in _long_attention_symbols(tree, activation_config=True)) == [5, 6, 9, 10]
