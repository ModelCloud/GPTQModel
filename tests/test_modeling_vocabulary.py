# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Enforce MODELING_VOCABULARY.md without importing any model dependencies."""

import ast
from pathlib import Path

import pcre


def _legacy_head_member(node, *, modeling=False, attn=False):
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if (isinstance(value, ast.BinOp) and isinstance(value.op, ast.FloorDiv)
                and isinstance(value.right, ast.Attribute) and value.right.attr == "attn_heads"
                or isinstance(value, ast.Attribute) and value.attr in {"attention_head_size", "head_dim"}):
            if any(isinstance(t, ast.Attribute) and t.attr == "width"
                   and isinstance(t.value, ast.Name) and t.value.id == "self" for t in targets):
                return "width"
        return None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        name = node.attr
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        name = node.name
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in {"getattr", "setattr", "hasattr", "delattr"} and len(node.args) >= 2
          and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
          and isinstance(node.args[1], ast.Constant)):
        name = node.args[1].value
    else:
        return None
    if name in {"k_head_dim", "v_head_dim"} and (attn or modeling):
        return name
    if attn and name in {
        "heads", "n_heads", "num_heads", "num_attention_heads",
        "head_width", "dim_head", "dim", "depth", "key_dim", "value_dim",
        "head_k_dim", "head_v_dim", "num_k_heads", "num_v_heads",
    }:
        return name
    if modeling and name in {"num_key_value_heads", "num_kv_heads"}:
        return name
    if name in {"head_size", "attention_head_size", "attn_head_size"}:
        return name
    return None


def _attn_head_aliases(tree):
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and cls.name.endswith("Attn"):
            for node in ast.walk(cls):
                # A local heads() helper reshapes tensors and is not a stored count.
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node not in cls.body:
                    continue
                if name := _legacy_head_member(node, attn=True):
                    yield node.lineno, name


def test_query_head_count_is_scoped_to_attn():
    tree = ast.parse("""
class CrossAttn:
    def forward(self, config):
        self.attn_heads = config.num_attention_heads
        self.heads = config.decoder_attention_heads
        return getattr(self, "num_heads")
    def reshape(self):
        def heads(tensor):
            return tensor.view(self.attn_heads, -1)
class Mixer:
    def forward(self):
        return self.heads
""")
    assert sorted(_attn_head_aliases(tree)) == [(5, "heads"), (6, "num_heads")]


def test_attn_widths_are_explicit():
    tree = ast.parse("""
class VisionAttn:
    def __init__(self, config):
        self.hidden_size = config.hidden_size
        self.head_dim = config.dim_head
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.value_dim
        self.k_head_dim = config.k_head_dim
        self.v_head_dim = config.v_head_dim
        self.dim = config.head_dim
        self.head_width = config.dim_head
        self.key_dim = config.linear_key_head_dim
        setattr(self, "value_dim", 32)
class RotaryEmbedding:
    def __init__(self, dim):
        self.dim = dim
""")
    assert sorted(name for _, name in _attn_head_aliases(tree)) == [
        "dim", "head_width", "k_head_dim", "key_dim", "v_head_dim", "value_dim",
    ]


def test_head_dim_contract_preserves_external_config():
    tree = ast.parse("""
self.head_dim = config.attention_head_size
self.width = config.hidden_size // self.attn_heads
self.width: int = config.attention_head_size
self.width = config.hidden_size
self.head_size: int = 64
getattr(self, "attn_head_size")
@property
def attention_head_size(self):
    return self.head_dim
""")
    assert sorted(name for node in ast.walk(tree) if (name := _legacy_head_member(node))) == [
        "attention_head_size", "attn_head_size", "head_size", "width", "width",
    ]


def test_computed_kv_count_uses_canonical_member():
    tree = ast.parse("""
self.kv_heads = config.num_key_value_heads
self.num_key_value_heads = self.attn_heads // groups
setattr(self, "num_kv_heads", 1)
""")
    assert sorted(name for node in ast.walk(tree) if (name := _legacy_head_member(node, modeling=True))) == [
        "num_key_value_heads", "num_kv_heads",
    ]


def test_cache_kv_head_vocabulary():
    runtime = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports/runtime"
    for filename in ("cache.py", "generation_mixin.py", "distributed_parallel.py", "paged_attention_cache.py"):
        source = (runtime / filename).read_text(encoding="utf-8")
        assert not pcre.search(r"\b(?:layer_)?num_heads?\b", source), filename

    # Config attributes and wire keys keep their published spellings.
    legacy = {"num_attention_heads", "num_key_value_heads", "num_kv_heads", "find_num_key_value_heads"}
    for filename in ("paged_attention_cache.py", "configuration.py", "continuous_batching/utils.py",
                     "continuous_batching/__init__.py"):
        source = (runtime / filename).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, (ast.arg, ast.keyword)):
                name = node.arg
            elif isinstance(node, (ast.FunctionDef, ast.alias)):
                name = node.name
            else:
                continue
            assert name not in legacy, (filename, node.lineno, name)


def test_runtime_head_count_locals():
    root = Path(__file__).resolve().parents[1]
    runtime = root / "gptqmodel/models/ports/runtime"
    legacy = {"n_rep", "n_head", "n_kv_head", "num_heads", "num_kv_heads", "num_key_heads", "num_value_heads",
              "num_attention_heads", "num_key_value_heads"}
    violations = []
    # Attribute reads and constructor keywords can reference published config fields.
    for path in (*runtime.rglob("*.py"), root / "tests/test_runtime_gguf_quantizer.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Name, ast.arg)):
                name = node.id if isinstance(node, ast.Name) else node.arg
                if name in legacy:
                    violations.append((path.name, node.lineno, name))
    assert not violations


def test_kv_vocabulary():
    root = Path(__file__).resolve().parents[1]
    # Match entire identifiers, including quoted dict keys and dynamic attribute names.
    # Published num_key_value_heads and its family-specific variants remain wire fields.
    legacy = pcre.compile(
        r"\b(?:(?:configured_|global_|linear_|sliding_attn_|swa_)?key_value_heads(?:_per_layer)?"
        r"|num_key_value_groups|num_kv_groups|key_value_head_dim)\b"
    )
    violations = []
    for directory in ("gptqmodel", "gptqmodel_torch", "tests", "scripts", "tools"):
        for path in (root / directory).rglob("*.py"):
            if path == Path(__file__).resolve():
                continue
            source = path.read_text(encoding="utf-8")
            if "key_value_" in source or "num_kv_groups" in source:
                for match in legacy.finditer(source):
                    violations.append((str(path.relative_to(root)), source.count("\n", 0, match.start()) + 1, match[0]))
    assert not violations


def test_attention_module_vocabulary():
    root = Path(__file__).resolve().parents[1]
    models = root / "gptqmodel" / "models"
    definitions = models / "definitions"
    legacy_names = (
        "attention_heads",
        "attention_heads_per_layer",
        "num_attention_heads_per_partition",
        "hidden_size_per_attention_head",
        "swa_attention_heads",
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
            modeling = path.name.startswith("modeling") or path == models / "ports/runtime/cache.py"
            check_attn = "Attn" in source
            if not check_attn and not any(
                token in source for token in (*legacy_names, "k_head_dim", "v_head_dim", "head_size", "self.width", "num_key_value_heads")
            ):
                continue
            tree = ast.parse(source)
            if check_attn:
                violations.extend((str(path.relative_to(root)), *item) for item in _attn_head_aliases(tree))
            external = set()
            if path == root / "gptqmodel_torch/attention_keys.py":
                for func in tree.body:
                    if isinstance(func, ast.FunctionDef) and func.name == "resolve_post_attn_layernorm":
                        external.update(ast.walk(func))
            for node in ast.walk(tree):
                if name := _legacy_head_member(node, modeling=modeling):
                    violations.append((str(path.relative_to(root)), node.lineno, name))
                if isinstance(node, ast.Attribute) and node.attr in legacy_names:
                    violations.append((str(path.relative_to(root)), node.lineno, node.attr))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) >= 2:
                    if node.func.id in {"getattr", "setattr", "hasattr", "delattr"}:
                        key = node.args[1]
                        if (node in external and node.func.id == "getattr"
                                and isinstance(key, ast.Constant) and key.value == "post_attention_layernorm"):
                            continue
                        if isinstance(key, ast.Constant) and key.value in legacy_names:
                            violations.append((str(path.relative_to(root)), node.lineno, key.value))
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


def _long_attn_symbols(tree, *, bert_container=False, activation_config=False):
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
            if node.name in {
                "attention_type", "full_attention_layers", "relative_attention_num_buckets",
                "relative_attention_max_distance", "encoder_attention_heads", "decoder_cross_attention_heads",
                "sliding_attention", "recurrent_attention",
            } and any(isinstance(d, ast.Name) and d.id == "property" or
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
                "ports/mobilebert/modeling.py",
                "ports/convbert/__init__.py",
                "ports/luke/modeling.py",
                "ports/native/roberta/modeling_roberta.py",
            }
            for node in _long_attn_symbols(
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
    assert sorted(node.lineno for node in _long_attn_symbols(tree)) == [2, 3, 4, 5, 6, 6, 7, 9, 10, 10]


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
    assert sorted(n.lineno for n in _long_attn_symbols(tree, activation_config=True)) == [5, 6, 9, 10]


def _long_attn_constants(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.alias):
            name = node.asname or node.name
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            name = node.attr
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {"getattr", "setattr", "hasattr", "delattr"} and len(node.args) >= 2
              and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            name = node.args[1].value
        else:
            continue
        if "ATTENTION" in name and name.isupper() and name not in {
            "META_FIELD_CALIBRATION_ATTENTION_SINK_POLICIES", "META_FIELD_CALIBRATION_EXCLUDE_ATTENTION_SINKS",
        }:
            yield node.lineno, name


def test_attn_constant_contract():
    tree = ast.parse("""
ALL_ATTENTION_FUNCTIONS = {}
from upstream import ALL_ATTENTION_FUNCTIONS as ALL_ATTN_FUNCTIONS
obj.M2_ATTENTION_TABLE = framework.ALL_MASK_ATTENTION_FUNCTIONS
getattr(obj, "OLD_ATTENTION_TABLE")
""")
    assert sorted(_long_attn_constants(tree)) == [
        (2, "ALL_ATTENTION_FUNCTIONS"), (4, "M2_ATTENTION_TABLE"), (5, "OLD_ATTENTION_TABLE"),
    ]


def test_package_constants_use_attn():
    root = Path(__file__).resolve().parents[1]
    violations = []
    for directory in ("gptqmodel", "gptqmodel_torch", "tests", "scripts"):
        for path in (root / directory).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "ATTENTION" in source:
                violations.extend((str(path.relative_to(root)), *item) for item in _long_attn_constants(ast.parse(source)))
    assert not violations


def test_runtime_and_test_helpers_use_attn():
    root = Path(__file__).resolve().parents[1]
    runtime = root / "gptqmodel/models/ports/runtime"
    # Names consumed by framework generation and output protocols.
    public = {
        runtime / "generation_mixin.py": {"_prepare_attention_mask_for_generation"},
        runtime / "generation_candidate.py": {"_prepare_attention_mask"},
        runtime / "configuration.py": {"output_attentions", "validate_output_attentions"},
        runtime / "outputs.py": {
            "BaseModelOutputWithPastAndCrossAttentions", "BaseModelOutputWithPoolingAndCrossAttentions",
            "BaseModelOutputWithNoAttention", "CausalLMOutputWithCrossAttentions",
        },
    }
    violations = []
    for directory in (runtime, root / "tests", root / "scripts"):
        for path in directory.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "attention" not in source.lower():
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name.startswith("test_") or node.name in public.get(path, ()):
                        continue
                    if "attention" in node.name.lower():
                        violations.append((str(path.relative_to(root)), node.lineno, node.name))
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == "attention":
                    violations.append((str(path.relative_to(root)), node.lineno, node.id))
    assert not violations


def _kv_group_aliases(target, value):
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        for member, item in zip(target.elts, value.elts):
            yield from _kv_group_aliases(member, item)
    elif (isinstance(target, (ast.Name, ast.Attribute))
          and isinstance(value, ast.BinOp) and isinstance(value.op, ast.FloorDiv)):
        def field(node):
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                return node.slice.value
            return getattr(node, "attr", getattr(node, "id", None))

        if field(value.left) in {"heads", "attn_heads"} and field(value.right) in {"kv_heads", "kv_n_heads", "kv"}:
            name = field(target)
            if name != "kv_groups":
                yield name


def test_kv_group_ratio_distinguishes_other_groups():
    tree = ast.parse("""
repeats = heads // kv_heads
self.head_dim, self.groups = dim, heads // kv
self.n_rep = config.attn_heads // config.kv_heads
self.group_size = config["attn_heads"] // self.kv_heads
self.kv_groups = heads // kv_heads
self.groups = width // self.group_size
self.kv_heads = self.attn_heads // self.kv_groups
""")
    assert [name for node in tree.body for name in _kv_group_aliases(node.targets[0], node.value)] == [
        "repeats", "groups", "n_rep", "group_size",
    ]


def test_model_members_use_canonical_dimensions_and_fusions():
    root = Path(__file__).resolve().parents[1]
    violations = []
    for directory in (root / "gptqmodel/models/ports", root / "gptqmodel_torch"):
        for path in directory.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if not any(token in source for token in ("self.num_", "self.vocab_size", "self.qkv", "self.gate_up", "//")):
                continue
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for alias in _kv_group_aliases(target, node.value):
                        violations.append((str(path.relative_to(root)), node.lineno, alias))
                    if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                            and target.value.id == "self"):
                        continue
                    if target.attr in {"qkv", "gate_up"}:
                        violations.append((str(path.relative_to(root)), node.lineno, target.attr))
                    if isinstance(node.value, ast.Attribute) and (target.attr, node.value.attr) in {
                        ("num_heads", "attn_heads"), ("num_attention_heads", "attn_heads"),
                        ("num_key_value_heads", "kv_heads"), ("num_kv_heads", "kv_heads"),
                        ("vocab_size", "vocab"), ("num_experts_per_tok", "experts_per_token"),
                        ("num_layers", "layers_hidden"), ("num_shared_experts", "shared_experts"),
                    }:
                        violations.append((str(path.relative_to(root)), node.lineno, target.attr))
    assert not violations
