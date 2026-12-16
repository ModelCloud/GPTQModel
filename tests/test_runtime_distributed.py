# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned distributed loading configuration."""

import ast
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


def test_from_pretrained_converts_distributed_config_mapping(tmp_path):
    from ricursive_test_utils import make_model

    model = make_model()
    model.save_pretrained(tmp_path)
    loaded = type(model).from_pretrained(tmp_path, distributed_config={}, local_files_only=True)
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
