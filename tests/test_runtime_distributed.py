# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned distributed loading configuration."""

import ast
import contextlib
import json
from pathlib import Path

import pytest

from gptqmodel.models.ports.runtime import DistributedConfig
from gptqmodel.models.ports.runtime import distributed as runtime_distributed


def test_defaults_and_derived_sizes():
    config = DistributedConfig()
    assert config.to_dict() == {
        "tp_size": 1,
        "tp_plan": None,
        "enable_sequence_parallel": False,
        "enable_expert_parallel": False,
        "fsdp_size": 1,
        "dp_replicate_size": 1,
        "fsdp_plan": None,
        "fsdp_cpu_offload": False,
        "fsdp_mixed_precision": False,
        "pp_size": 1,
        "ep_size": 1,
        "ep_plan": None,
        "ep_implementation": "auto",
    }
    assert config.dp_size == 1
    assert config.efsdp_size == 1


def test_rejects_non_positive_sizes():
    for field in ("tp_size", "fsdp_size", "dp_replicate_size", "pp_size", "ep_size"):
        with pytest.raises(ValueError):
            DistributedConfig(**{field: 0})


def test_derives_tp_size_from_world_size(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    config = DistributedConfig(tp_plan="auto", fsdp_size=2)
    assert config.tp_size == 4
    assert config.dp_size == 2
    assert config.efsdp_size == 8


def test_rejects_world_size_not_divisible_by_other_parallel_sizes(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "3")
    with pytest.raises(ValueError, match="must be divisible"):
        DistributedConfig(tp_plan="auto", fsdp_size=2)


def test_expert_parallel_size_validation():
    with pytest.raises(ValueError, match="multiple of"):
        DistributedConfig(tp_size=2, ep_size=3)
    with pytest.raises(ValueError, match="divide"):
        DistributedConfig(tp_size=2, fsdp_size=1, ep_size=4)

    config = DistributedConfig(tp_size=2, fsdp_size=2, ep_size=4)
    assert config.efsdp_size == 1


def test_rejects_fsdp_with_pipeline_parallelism():
    with pytest.raises(ValueError, match="Combining FSDP"):
        DistributedConfig(fsdp_size=2, pp_size=2)


def test_legacy_enable_expert_parallel_sets_ep_size():
    with pytest.warns(FutureWarning, match="enable_expert_parallel"):
        config = DistributedConfig(tp_size=2, enable_expert_parallel=True)
    assert config.ep_size == 2
    assert config.tp_plan == {}
    assert config.enable_expert_parallel is True


def test_explicit_ep_size_takes_precedence_over_legacy_flag():
    config = DistributedConfig(tp_size=2, fsdp_size=2, ep_size=4, enable_expert_parallel=True)
    assert config.ep_size == 4
    assert config.tp_plan is None


def test_plan_types_are_validated():
    with pytest.raises(ValueError, match="ep_plan"):
        DistributedConfig(ep_plan=[])
    with pytest.raises(ValueError, match="fsdp_plan"):
        DistributedConfig(fsdp_plan=[])


def test_resolved_ep_plan_validation(monkeypatch):
    config = DistributedConfig(tp_size=2, ep_size=2)
    config._validate_resolved_ep_plan({})
    config._validate_resolved_ep_plan({"experts": "grouped_gemm"})

    monkeypatch.setattr(runtime_distributed, "is_torch_greater_or_equal", lambda _version: False)
    with pytest.raises(OSError, match="torch>=2.7"):
        config._validate_resolved_ep_plan({"experts": "ep_dispatch_experts"})

    pipeline_config = DistributedConfig(tp_size=2, pp_size=2, ep_size=2)
    with pytest.raises(ValueError, match="pipeline parallelism"):
        pipeline_config._validate_resolved_ep_plan({"experts": "ep_dispatch_experts"})


def test_dict_and_json_round_trip(tmp_path):
    config = DistributedConfig(tp_size=2)
    restored = DistributedConfig.from_dict(
        {**config.to_dict(), "unknown": 1},
        pp_size=2,
    )
    assert restored.tp_size == 2
    assert restored.pp_size == 2

    text = config.to_json_string()
    assert json.loads(text)["tp_size"] == 2
    path = tmp_path / "distributed.json"
    config.to_json_file(path)
    assert path.read_text() == text
    assert repr(config) == f"DistributedConfig {text}"


def test_framework_distributed_mixin_accepts_package_config():
    from transformers.distributed.mixin import DistributedMixin

    config = DistributedConfig()
    prepared, device_map, mesh_manager = DistributedMixin.prepare_distribute_model(config)
    assert prepared is config
    assert device_map is None
    assert mesh_manager is None


def test_prepare_distribute_model_single_rank_matches_framework():
    from transformers.distributed.mixin import DistributedMixin

    assert runtime_distributed.prepare_distribute_model(None) == (None, None, None)

    config = DistributedConfig()
    sentinel = {"": "cpu"}
    assert runtime_distributed.prepare_distribute_model(config, sentinel) == (config, sentinel, None)
    assert DistributedMixin.prepare_distribute_model(config, sentinel) == (config, sentinel, None)

    converted, device_map, mesh_manager = runtime_distributed.prepare_distribute_model({}, sentinel)
    assert isinstance(converted, DistributedConfig)
    assert device_map is sentinel
    assert mesh_manager is None


def test_prepare_distribute_model_rejects_tp_with_device_map():
    from transformers.distributed.mixin import DistributedMixin

    config = DistributedConfig(tp_size=2)
    for prepare in (
        runtime_distributed.prepare_distribute_model,
        DistributedMixin.prepare_distribute_model,
    ):
        with pytest.raises(ValueError, match="mutually exclusive"):
            prepare(config, device_map={"": "cpu"})


def test_prepare_distribute_model_requires_torch_28_for_fsdp(monkeypatch):
    monkeypatch.setattr(runtime_distributed, "is_torch_greater_or_equal", lambda _version: False)
    with pytest.raises(OSError, match=r"torch>=2\.8"):
        runtime_distributed.prepare_distribute_model(DistributedConfig(fsdp_size=2))


class _FakeMesh:
    def __init__(self, name):
        self.name = name
        self.requests = []

    def __getitem__(self, dims):
        self.requests.append(dims)
        return (self.name, dims)


def test_distributed_device_mesh_selects_dense_and_expert_axes():
    dense = _FakeMesh("dense")
    expert = _FakeMesh("expert")
    mesh = runtime_distributed.DistributedDeviceMesh(dense, expert)

    assert mesh.get_mesh("tp") == ("dense", ("tp",))
    assert mesh.get_mesh(("pp", "fsdp", "tp")) == ("dense", ("pp", "fsdp", "tp"))
    assert mesh.get_mesh("ep") == ("expert", ("ep",))
    assert mesh.get_mesh(("pp", "efsdp", "ep")) == ("expert", ("pp", "efsdp", "ep"))


def test_get_distributed_backend_maps_and_rejects_unknown():
    assert runtime_distributed.get_distributed_backend("cuda") == "nccl"
    assert runtime_distributed.get_distributed_backend("cpu") == "gloo"
    with pytest.raises(ValueError, match="No distributed backend"):
        runtime_distributed.get_distributed_backend("unknown")


def test_prepare_distribute_model_initializes_mesh(monkeypatch):
    import torch

    created = []
    initialized = []

    def fake_init_device_mesh(device_type, mesh_shape, mesh_dim_names):
        created.append((device_type, mesh_shape, mesh_dim_names))
        return _FakeMesh(f"mesh{len(created) - 1}")

    monkeypatch.setattr(runtime_distributed, "_current_device_type", lambda: "cpu")
    monkeypatch.setattr(
        runtime_distributed,
        "_ensure_torch_distributed",
        lambda device_type: initialized.append(device_type),
    )
    monkeypatch.setattr(runtime_distributed, "_bind_local_device", lambda device_type, rank: torch.device("cpu"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "init_device_mesh", fake_init_device_mesh)

    config = DistributedConfig(tp_size=2)
    prepared, device_map, mesh_manager = runtime_distributed.prepare_distribute_model(config)

    assert prepared is config
    assert device_map == torch.device("cpu")
    assert initialized == ["cpu"]
    assert created == [
        ("cpu", (1, 1, 1, 2), ("pp", "dp_replicate", "fsdp", "tp")),
        ("cpu", (1, 1, 2, 1), ("pp", "dp_replicate", "efsdp", "ep")),
    ]
    assert mesh_manager.get_mesh("tp") == ("mesh0", ("tp",))


def test_initialize_distributed_mesh_rejects_world_size_mismatch(monkeypatch):
    import torch

    monkeypatch.setattr(runtime_distributed, "_current_device_type", lambda: "cpu")
    monkeypatch.setattr(runtime_distributed, "_ensure_torch_distributed", lambda device_type: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    with pytest.raises(RuntimeError, match="requires 2 processes"):
        runtime_distributed.initialize_distributed_mesh(DistributedConfig(tp_size=2))


def test_initialize_distributed_mesh_rejects_tp_on_mps(monkeypatch):
    monkeypatch.setattr(runtime_distributed, "_current_device_type", lambda: "mps")
    with pytest.raises(RuntimeError, match="MPS"):
        runtime_distributed.initialize_distributed_mesh(DistributedConfig(tp_size=2))


def test_load_converts_distributed_config_mapping(tmp_path):
    from ricursive_test_utils import make_model

    model = make_model()
    model.save(tmp_path)
    loaded = type(model).load(tmp_path, distributed_config={}, local_files_only=True)
    assert isinstance(loaded.config.distributed_config, DistributedConfig)
    assert loaded.config.distributed_config.tp_size == 1


def _transformers_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            found.append(node.module)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if alias.name.startswith("transformers"))
    return found


def test_runtime_distributed_does_not_import_transformers():
    path = Path("gptqmodel/models/ports/runtime/distributed.py")
    assert _transformers_imports(path) == []


def test_checkpoint_io_does_not_import_framework_distributed_config():
    path = Path("gptqmodel/models/ports/runtime/checkpoint_io.py")
    assert "transformers.distributed.configuration_utils" not in _transformers_imports(path)


def test_distributed_apply_does_not_import_framework_distributed_mixin():
    path = Path("gptqmodel/models/ports/runtime/distributed_apply.py")
    assert "transformers.distributed.mixin" not in _transformers_imports(path)


def test_distributed_apply_modules_do_not_import_transformers():
    for name in ("distributed_apply", "distributed_parallel", "distributed_fsdp", "distributed_pipeline"):
        path = Path(f"gptqmodel/models/ports/runtime/{name}.py")
        assert _transformers_imports(path) == [], name


def test_supported_parallel_styles_match_framework_registry():
    import transformers.distributed.expert_parallel  # noqa: F401 - registers EP styles
    import transformers.distributed.tensor_parallel  # noqa: F401 - registers TP styles
    from transformers.distributed.parallel_utils import ALL_PARALLEL_STYLES

    from gptqmodel.models.ports.runtime import distributed_apply

    # Framework registration order depends on the first imported parallel backend.
    assert set(distributed_apply._ALL_PARALLEL_STYLES) == set(ALL_PARALLEL_STYLES.keys())


def test_supported_fsdp_styles_match_framework_registry():
    from transformers.distributed.fsdp import ALL_FSDP_STYLES as framework_styles

    from gptqmodel.models.ports.runtime import distributed_fsdp

    assert tuple(distributed_fsdp.ALL_FSDP_STYLES) == tuple(framework_styles)


def test_plan_helpers_match_framework():
    import transformers.distributed.parallel_utils as framework_parallel

    from gptqmodel.models.ports.runtime import distributed_apply

    for name in ("layers.12.mlp.gate.weight", "model.layers.0.self_attn.q.weight", "w1"):
        assert distributed_apply.replace_layer_number_by_wildcard(name) == (
            framework_parallel.replace_layer_number_by_wildcard(name)
        )

    plan = {"layers.*.weight": "colwise", "layers.*.mlp": "rowwise"}
    for name, is_weight in (
        ("layers.0.weight", True),
        ("layers.0.mlp", False),
        ("layers.0.mlp.gate.weight", True),
        ("layers.0.other", True),
    ):
        assert distributed_apply._get_parameter_plan(name, plan, is_weight=is_weight) == (
            framework_parallel._get_parameter_plan(name, plan, is_weight=is_weight)
        )


class _PlanModel:
    """Minimal model surface needed by plan resolution."""

    def __init__(self, tp_plan=None, ep_plan=None, fsdp_plan=None, dtype_plan=None):
        from types import SimpleNamespace

        import torch
        from torch import nn

        self._torch = torch
        self._config = SimpleNamespace()
        self._dtype_plan = dict(dtype_plan or {})
        self._root = nn.Module()
        self._root.layers = nn.ModuleList([nn.Module()])
        self._root.layers[0].self_attn = nn.Linear(4, 4)
        self._root.layers[0].mlp = nn.Module()
        self._root.layers[0].mlp.experts = nn.Linear(4, 4)
        self._root.embed_tokens = nn.Embedding(8, 4)
        self._root.lm_head = nn.Linear(4, 8, bias=False)
        self._tp_plan = dict(tp_plan or {})
        self._ep_plan = dict(ep_plan or {})
        self._fsdp_plan = dict(fsdp_plan or {})
        self._pp_plan = {}
        self._device_mesh = None
        self._is_distributed_loading_by_transformers = False
        self._mesh_manager = None
        self._tp_size = None
        self._fsdp_size = None
        self.all_tied_weights_keys = {}

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        self._config = value

    def named_modules(self, *args, **kwargs):
        return self._root.named_modules(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        return self._root.named_parameters(*args, **kwargs)

    def named_children(self):
        return self._root.named_children()

    def get_submodule(self, name):
        return self._root.get_submodule(name)

    def get_input_embeddings(self):
        return self._root.embed_tokens

    def get_output_embeddings(self):
        return self._root.lm_head

    @property
    def dtype(self):
        return self._torch.float32

    def _get_dtype_plan(self, dtype):
        return dict(self._dtype_plan)

    @property
    def tp_plan(self):
        return self._tp_plan

    @tp_plan.setter
    def tp_plan(self, plan):
        self._tp_plan = {} if plan is None else plan

    @property
    def ep_plan(self):
        return self._ep_plan

    @ep_plan.setter
    def ep_plan(self, plan):
        self._ep_plan = {} if plan is None else plan

    @property
    def fsdp_plan(self):
        return self._fsdp_plan

    @fsdp_plan.setter
    def fsdp_plan(self, plan):
        self._fsdp_plan = {} if plan is None else plan


def test_resolve_parallel_plans_matches_framework():
    from transformers.distributed.mixin import DistributedMixin

    from gptqmodel.models.ports.runtime import distributed_apply

    class FrameworkPlanModel(DistributedMixin, _PlanModel):
        pass

    tp_plan = {
        "layers.*.self_attn": "colwise",
        "layers.*.mlp.experts": "grouped_gemm",
        "embed_tokens": "embedding_rowwise",
    }
    ep_plan = {"layers.*.mlp.experts": "ep_dispatch_experts"}
    fsdp_plan = {"layers.*": "free_full_weight", "lm_head": "keep_full_weight"}
    config = DistributedConfig(tp_size=2, ep_size=2, fsdp_size=2)

    ours = distributed_apply.resolve_parallel_plans(
        _PlanModel(tp_plan, ep_plan, fsdp_plan), config
    )
    theirs = FrameworkPlanModel(tp_plan, ep_plan, fsdp_plan)._resolve_parallel_plans(config)
    assert ours == theirs


def test_resolve_parallel_plans_validates_styles_and_overrides():
    from gptqmodel.models.ports.runtime import distributed_apply

    with pytest.raises(ValueError, match="Unsupported `tp_plan` styles"):
        distributed_apply.resolve_parallel_plans(
            _PlanModel(tp_plan={"layers.*.self_attn": "bogus"}), DistributedConfig(tp_size=2)
        )

    with pytest.raises(ValueError, match="`tp_plan` keys"):
        distributed_apply.resolve_parallel_plans(
            _PlanModel(), DistributedConfig(tp_size=2, tp_plan={"missing": "colwise"})
        )

    with pytest.raises(ValueError, match="has no `tp_plan`"):
        distributed_apply.resolve_parallel_plans(_PlanModel(), DistributedConfig(tp_size=2))


def test_resolve_parallel_plans_adds_fp32_fsdp_group():
    from gptqmodel.models.ports.runtime import distributed_apply

    model = _PlanModel(
        fsdp_plan={"layers.*": "free_full_weight"},
        dtype_plan={"layers.*.self_attn.weight": "float32"},
    )
    _, _, fsdp_plan = distributed_apply.resolve_parallel_plans(
        model, DistributedConfig(fsdp_size=2)
    )
    assert fsdp_plan["layers.0.self_attn"] == "free_full_weight"


def test_maybe_distribute_model_delegates_tp_plan(monkeypatch):
    from gptqmodel.models.ports.runtime import distributed_apply

    calls = []

    def fake_apply(model, mesh, plan):
        calls.append((model, mesh, plan))
        return model

    monkeypatch.setattr(distributed_apply, "apply_tensor_parallelism", fake_apply)
    model = _PlanModel(tp_plan={"layers.*.self_attn.weight": "colwise"})
    mesh = _FakeMesh("dense")
    manager = runtime_distributed.DistributedDeviceMesh(mesh, _FakeMesh("expert"))
    config = DistributedConfig(tp_size=2)

    assert distributed_apply.maybe_distribute_model(model, config, None) is model
    assert distributed_apply.maybe_distribute_model(model, config, manager) is model
    assert model._mesh_manager is manager
    assert model._device_mesh == ("dense", ("pp", "fsdp", "tp"))
    assert model._is_distributed_loading_by_transformers is True
    assert model._tp_size == 2
    assert len(calls) == 1
    called_model, called_mesh, called_plan = calls[0]
    assert called_model is model
    assert called_mesh == ("dense", ("tp",))
    assert called_plan == {"layers.0.self_attn.weight": "colwise"}


def test_maybe_distribute_model_delegates_pipeline_expert_and_fsdp(monkeypatch):
    from gptqmodel.models.ports.runtime import distributed_apply

    calls = []

    def fake_pipeline(model, mesh):
        calls.append(("pp", mesh))
        return model

    def fake_tensor(model, mesh, plan):
        calls.append(("tp", mesh, plan))
        return model

    def fake_expert(model, ep_mesh, tp_mesh, plan, ep_implementation="auto"):
        calls.append(("ep", ep_mesh, tp_mesh, plan, ep_implementation))
        return model

    def fake_fsdp(model, mesh_manager, fsdp_plan, ep_plan):
        calls.append(("fsdp", mesh_manager, fsdp_plan, ep_plan))
        return model

    monkeypatch.setattr(distributed_apply, "apply_pipeline_parallelism", fake_pipeline)
    monkeypatch.setattr(distributed_apply, "apply_tensor_parallelism", fake_tensor)
    monkeypatch.setattr(distributed_apply, "apply_expert_parallelism", fake_expert)
    monkeypatch.setattr(distributed_apply, "apply_fully_sharded_data_parallelism", fake_fsdp)

    tp_plan = {"layers.0.self_attn.weight": "colwise"}
    ep_plan = {"layers.0.mlp.experts": "ep_dispatch_experts"}
    fsdp_plan = {"layers.0": "free_full_weight"}
    monkeypatch.setattr(
        distributed_apply,
        "resolve_parallel_plans",
        lambda _model, _config: (tp_plan, ep_plan, fsdp_plan),
    )

    mesh = _FakeMesh("dense")
    manager = runtime_distributed.DistributedDeviceMesh(mesh, _FakeMesh("expert"))
    model = _PlanModel()
    config = DistributedConfig(tp_size=2, pp_size=2, ep_size=2)

    assert distributed_apply.maybe_distribute_model(model, config, manager) is model
    assert calls == [
        ("pp", ("dense", ("pp",))),
        ("tp", ("dense", ("tp",)), tp_plan),
        ("ep", ("expert", ("ep",)), ("dense", ("tp",)), ep_plan, "auto"),
    ]

    calls.clear()
    model = _PlanModel()
    config = DistributedConfig(fsdp_size=2)
    assert distributed_apply.maybe_distribute_model(model, config, manager) is model
    assert calls == [("fsdp", manager, fsdp_plan, ep_plan)]


@contextlib.contextmanager
def _single_rank_process_group(tmp_path):
    import torch.distributed as dist

    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    if dist.is_initialized():
        if dist.get_world_size() != 1:
            pytest.skip("single-rank process group required")
        yield
        return
    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_apply_tensor_parallelism_shards_and_preserves_forward(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor

    from gptqmodel.models.ports.runtime import distributed_apply, distributed_parallel

    class TinyTPModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            from types import SimpleNamespace

            self.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.layers[0].self_attn = torch.nn.Module()
            self.layers[0].self_attn.q = torch.nn.Linear(4, 4, bias=False)
            self.config = SimpleNamespace(
                get_text_config=lambda: self.config,
                hidden_size=4,
                num_attention_heads=1,
                head_dim=4,
            )
            self.tp_plan = {"layers.*.self_attn.q": "colwise"}
            self.ep_plan = {}
            self.fsdp_plan = {}
            self._mesh_manager = None

        def forward(self, x):
            return self.layers[0].self_attn.q(x)

    torch.manual_seed(0)
    model = TinyTPModel()
    inputs = torch.randn(2, 4)
    with torch.no_grad():
        expected = model(inputs)

    with _single_rank_process_group(tmp_path):
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))
        tp_plan, _, _ = distributed_apply.resolve_parallel_plans(model, DistributedConfig(tp_size=2))
        assert tp_plan == {
            "layers.0.self_attn.q.weight": "colwise",
            "layers.0.self_attn.q": "colwise",
        }
        distributed_parallel.apply_tensor_parallelism(model, mesh, tp_plan)

        linear = model.layers[0].self_attn.q
        assert isinstance(linear.weight, DTensor)
        assert linear._is_hooked is True
        with torch.no_grad():
            actual = model(inputs)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_apply_fully_sharded_data_parallelism_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.distributed.device_mesh import init_device_mesh

    from gptqmodel.models.ports.runtime import distributed_fsdp

    class TinyFSDPModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            from types import SimpleNamespace

            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.config = SimpleNamespace(distributed_config=DistributedConfig())

        def forward(self, x):
            return self.layers[0](x)

    class MeshManager:
        def __init__(self, mesh):
            self.mesh = mesh

        def get_mesh(self, _name):
            return self.mesh

    torch.manual_seed(0)
    model = TinyFSDPModel()
    inputs = torch.randn(2, 4)
    with torch.no_grad():
        expected = model(inputs)

    with _single_rank_process_group(tmp_path):
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
        result = distributed_fsdp.apply_fully_sharded_data_parallelism(
            model,
            MeshManager(mesh),
            {"layers.0": "free_full_weight"},
            {},
        )

        assert result is model
        assert model._is_fsdp_managed_module is True
        with torch.no_grad():
            actual = model(inputs)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_native_parallel_plan_reload_and_child_rules():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    ))
    assert model.tp_plan["lm_head"] == "colwise_gather_output"
    assert model.fsdp_plan["lm_head"] == "keep_full_weight"
    model.pp_plan["lm_head"][0].append("extra")
    model.tp_plan = None
    assert model.parallel_plan.tp == {}
    model.model.ep_plan = {"experts": "expert_parallel"}
    model.init_parallel_plans()
    assert model.pp_plan["lm_head"] == (["hidden_states"], ["logits"])
    assert model.tp_plan["lm_head"] == "colwise_gather_output"
    assert model.parallel_plan.ep["model.experts"] == "expert_parallel"
    assert "model.experts" not in model.parallel_defaults.ep
