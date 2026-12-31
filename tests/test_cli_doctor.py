# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""`gptqmodel doctor`: the report must describe this machine without failing.

The checks touch the live environment (torch build, GPUs, installed packages), so
these tests assert structure and behaviour rather than exact values - except for
the paths a user acts on: a missing required dependency must be a FAIL, a missing
optional one must not be, and a bad `--model` path must name the problem.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel.cli import doctor
from gptqmodel.cli.main import main


STATUSES = {"OK", "WARN", "FAIL", "INFO"}


def test_collect_reports_the_areas_a_bug_report_needs():
    checks = doctor.collect()

    assert checks
    areas = {check.area for check in checks}
    assert {"runtime", "torch", "deps", "env"} <= areas
    assert all(check.status in STATUSES for check in checks)


def test_json_and_table_share_the_same_rows():
    checks = doctor.collect()

    payload = doctor.to_json(checks)
    assert len(payload["checks"]) == len(checks)
    assert payload["failing"] == sum(check.status == "FAIL" for check in checks)

    table = doctor.render(checks)
    assert "area" in table and "result:" in table


def test_exit_code_follows_the_worst_status():
    good = [doctor.Check("x", "y", doctor.OK, "fine")]
    warned = [doctor.Check("x", "y", doctor.WARN, "meh")]
    failed = [doctor.Check("x", "y", doctor.FAIL, "broken")]

    assert doctor.exit_code(good) == 0
    assert doctor.exit_code(warned) == 0
    assert doctor.exit_code(warned, fail_on="warn") == 1
    assert doctor.exit_code(failed) == 1


def test_a_missing_required_dependency_is_a_failure(monkeypatch):
    optional = ("triton", "transformers")
    monkeypatch.setattr(
        doctor, "_module_version", lambda name: None if name in ("numpy", *optional) else "1.0"
    )
    monkeypatch.setattr(
        doctor, "_module_installed", lambda name: name not in ("numpy", *optional)
    )

    checks = doctor._dependency_checks()

    numpy = next(check for check in checks if check.name == "numpy")
    assert numpy.status == doctor.FAIL
    triton = next(check for check in checks if check.name == "triton")
    assert triton.status == doctor.INFO  # optional, absent is fine
    transformers = next(check for check in checks if check.name == "transformers")
    assert transformers.status == doctor.INFO  # test/parity dependency, absent is fine


def test_cli_writes_a_clean_json_file(tmp_path, capsys):
    report = tmp_path / "doctor.json"

    code = main(["doctor", "--json-out", str(report)])

    assert code in (0, 1)
    payload = json.loads(report.read_text())
    assert payload["checks"]
    assert "area" in capsys.readouterr().out


def test_cli_reports_a_bad_model_path(tmp_path, capsys):
    code = main(["doctor", "--model", str(tmp_path / "missing")])

    assert code == 1
    assert "model" in capsys.readouterr().out


def test_no_subcommand_is_a_usage_error():
    with pytest.raises(SystemExit) as raised:
        main([])

    assert raised.value.code == 2


def _write_custom_checkpoint(tmp_path):
    """A checkpoint whose config needs custom Python, like a remote-code model."""

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "custom",
                "architectures": ["Custom"],
                "auto_map": {"AutoConfig": "configuration_custom.CustomConfig"},
            }
        )
    )
    # transformers copies a dynamic module into a temporary directory before
    # importing it, so the marker path comes from the environment.
    (tmp_path / "configuration_custom.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "Path(os.environ['CLI_DOCTOR_EXECUTED']).write_text('yes')\n"
        "from transformers import PretrainedConfig\n\n"
        "class CustomConfig(PretrainedConfig):\n"
        "    model_type = 'custom'\n\n"
        "    @classmethod\n"
        "    def load(cls, src, **kwargs):\n"
        "        return cls.from_pretrained(src, **kwargs)\n"
    )
    return tmp_path


def test_a_custom_config_is_not_executed_by_default(monkeypatch, tmp_path):
    marker = tmp_path / "EXECUTED"
    monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")
    monkeypatch.setenv("CLI_DOCTOR_EXECUTED", str(marker))
    model = _write_custom_checkpoint(tmp_path)

    checks = doctor._model_checks(str(model))

    assert checks[0].status == doctor.FAIL
    assert "--trust-remote-code" in checks[0].detail
    assert "GPTQ_BYPASS_SAFETY_CHECKS=1" in checks[0].detail
    assert not marker.exists()


def test_remote_code_needs_both_the_flag_and_the_repository_bypass(monkeypatch, tmp_path):
    marker = tmp_path / "EXECUTED"
    monkeypatch.setenv("CLI_DOCTOR_EXECUTED", str(marker))
    model = _write_custom_checkpoint(tmp_path)
    monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)

    refused = doctor._model_checks(str(model), trust_remote_code=True)

    assert refused[0].name == "remote code"
    assert refused[0].status == doctor.FAIL
    assert not marker.exists()

    monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")
    allowed = doctor._model_checks(str(model), trust_remote_code=True)

    assert not any(check.status == doctor.FAIL for check in allowed)
    by_name = {check.name: check for check in allowed}
    assert by_name["architectures"].detail == "Custom"
    assert by_name["model_type"].detail == "custom"
    assert marker.exists()


def test_out_of_range_dependency_is_a_warning(monkeypatch):
    from packaging.requirements import Requirement

    monkeypatch.setattr(
        doctor,
        "_supported_specs",
        lambda: {"transformers": [Requirement("transformers>=5.25.1")]},
    )
    monkeypatch.setattr(
        doctor, "_module_version", lambda name: "5.24.0" if name == "transformers" else "1.0"
    )

    checks = doctor._dependency_checks()

    row = next(check for check in checks if check.name == "transformers")
    assert row.status == doctor.WARN
    assert "5.24.0" in row.detail and ">=5.25.1" in row.detail


def test_dependency_version_comes_from_metadata_without_importing_it(monkeypatch):
    real_version = doctor.importlib_metadata.version

    def version(distribution):
        return "1.2.3" if distribution == "triton" else real_version(distribution)

    monkeypatch.setattr(doctor.importlib_metadata, "version", version)

    row = next(check for check in doctor._dependency_checks() if check.name == "triton")

    assert row.status == doctor.OK
    assert row.detail == "1.2.3"


def test_extension_check_reports_the_torch_jit_cache(monkeypatch, tmp_path):
    artifact = tmp_path / "torch_extensions" / "py312_cu132" / "allspark_spike" / "allspark_spike.so"
    artifact.parent.mkdir(parents=True)
    artifact.touch()
    monkeypatch.setattr(doctor, "_torch_extension_artifacts", lambda: ([], [artifact]))

    row = doctor._extension_checks()[0]

    assert row.status == doctor.OK
    assert "JIT artifact" in row.detail
    assert "allspark_spike" in row.detail


def test_rocm_devices_use_hip_labels(monkeypatch):
    import types

    import torch

    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "AMD Radeon RX 9070")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (8 * 2**30, 16 * 2**30))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(gcnArchName="gfx1201"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda index: (_ for _ in ()).throw(AssertionError("ROCm must not be read as CUDA")),
    )

    row = doctor._gpu_checks()[0]

    assert row.name == "hip:0"
    assert "gfx1201" in row.detail

REPO_ROOT = Path(__file__).resolve().parents[1]
PORT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ports" / "xing4_0" / "assets"


def test_a_missing_dependency_is_a_message_not_a_traceback(tmp_path):
    """The console-script launcher must survive a broken install."""

    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "torch.py").write_text("raise ImportError('simulated missing torch')\n")
    env = os.environ.copy()
    env.pop("GPTQ_BYPASS_SAFETY_CHECKS", None)
    env["PYTHONPATH"] = os.pathsep.join([str(blocker), str(REPO_ROOT)])

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from gptqmodel_cli import main; raise SystemExit(main(['doctor']))",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 2
    assert "required dependency" in result.stderr
    assert "simulated missing torch" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_port_backed_model_is_not_told_to_enable_checkpoint_python():
    checks = doctor._model_checks(str(PORT_FIXTURE))

    assert not any(check.status == doctor.FAIL for check in checks)
    model_type = next(check for check in checks if check.name == "model_type")
    assert model_type.detail == "xing4_0"


def test_the_8k_kv_total_uses_bounded_storage():
    from transformers import MistralConfig

    config = MistralConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=1024,
        max_position_embeddings=8192,
    )
    from gptqmodel.utils.kv_cache import estimate_kv_cache

    expected = estimate_kv_cache(config).kv_bytes_for(8192)

    row = doctor._kv_cache_checks(config)[0]

    assert expected > 0
    assert f"{expected / 2**20:.1f} MiB" in row.detail
    assert "8k 0 MiB" not in row.detail


def test_a_sidecar_only_checkpoint_is_not_reported_as_dense(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    (tmp_path / "quantize_config.json").write_text(
        json.dumps({"bits": 4, "group_size": 32, "method": "gptq", "sym": True, "desc_act": False})
    )

    row = next(check for check in doctor._model_checks(str(tmp_path)) if check.name == "quantization")

    assert row.status == doctor.OK
    assert "4 bit" in row.detail
    assert "group 32" in row.detail


def test_the_generic_torch_cache_only_counts_registered_extensions(tmp_path, monkeypatch):
    from gptqmodel.utils import cache as cache_module

    generic = tmp_path / "generic"
    unrelated = generic / "py312" / "unrelated"
    unrelated.mkdir(parents=True)
    (unrelated / "libunrelated.so").touch()
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(generic))
    monkeypatch.setenv("GPTQMODEL_TORCH_EXTENSIONS_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(cache_module, "gptqmodel_cache_dir", lambda: tmp_path / "package")

    _package, found = doctor._torch_extension_artifacts()

    assert found == []

    registered = generic / "py312" / "gptqmodel_probe"
    registered.mkdir()
    (registered / "libprobe.so").touch()

    _package, found = doctor._torch_extension_artifacts()

    assert len(found) == 1


def test_the_package_jit_cache_is_counted(tmp_path, monkeypatch):
    from gptqmodel.utils import cache as cache_module

    build = tmp_path / "package_cache" / "torch_extensions" / "allspark" / "deadbeefdeadbeef"
    build.mkdir(parents=True)
    (build / "gptqmodel_allspark_ops.so").touch()
    monkeypatch.setenv("GPTQMODEL_TORCH_EXTENSIONS_DIR", str(tmp_path / "package_cache" / "torch_extensions"))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "generic"))
    monkeypatch.setattr(cache_module, "gptqmodel_cache_dir", lambda: tmp_path / "no_package_cache")

    package, generic = doctor._torch_extension_artifacts()

    assert len(package) == 1
    assert generic == []
    assert doctor._extension_checks()[0].status == doctor.OK


def test_dependency_verdict_follows_the_requirements(monkeypatch):
    from packaging.requirements import Requirement

    specs = {
        "accelerate": [Requirement("accelerate>=1.15.0")],
        "torchao": [Requirement("torchao>=0.18.0")],
    }
    monkeypatch.setattr(doctor, "_supported_specs", lambda: specs)
    monkeypatch.setattr(
        doctor, "_module_version", lambda name: {"accelerate": "1.14.0", "torchao": "0.17.0"}.get(name)
    )
    monkeypatch.setattr(doctor, "_module_installed", lambda name: name in specs)

    checks = doctor._dependency_checks()

    accelerate = next(check for check in checks if check.name == "accelerate")
    torchao = next(check for check in checks if check.name == "torchao")
    assert accelerate.status == doctor.WARN
    assert torchao.status == doctor.WARN
    assert ">=1.15.0" in accelerate.detail

def test_conflicting_quantization_configs_follow_the_loader(tmp_path):
    """The sidecar wins over an embedded `quantization_config`, like the loader."""

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "quantization_config": {
                    "quant_method": "gptq", "bits": 8, "group_size": 128,
                    "sym": True, "desc_act": False,
                },
            }
        )
    )
    (tmp_path / "quantize_config.json").write_text(
        json.dumps(
            {"quant_method": "gptq", "bits": 4, "group_size": 32, "sym": True, "desc_act": False}
        )
    )

    from gptqmodel.quantization.config import QuantizeConfig

    resolved = QuantizeConfig.load(str(tmp_path))
    row = next(check for check in doctor._model_checks(str(tmp_path)) if check.name == "quantization")

    assert row.status == doctor.OK
    assert f"{resolved.bits} bit" in row.detail
    assert f"group {resolved.group_size}" in row.detail
    assert "8 bit" not in row.detail


def test_an_unreadable_sidecar_fails_the_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )
    (tmp_path / "quantize_config.json").write_text("{")

    checks = doctor._model_checks(str(tmp_path))
    row = next(check for check in checks if check.name == "quantization")

    assert row.status == doctor.FAIL
    assert "unreadable" in row.detail
    assert doctor.exit_code(checks) == 1


def test_a_dense_checkpoint_without_a_sidecar_stays_informational(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )

    checks = doctor._model_checks(str(tmp_path))
    row = next(check for check in checks if check.name == "quantization")

    assert row.status == doctor.INFO
    assert row.detail == "unquantized checkpoint"
    assert doctor.exit_code(checks) == 0

def test_cli_exits_nonzero_on_an_unreadable_sidecar(tmp_path, capsys):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )
    (tmp_path / "quantize_config.json").write_text("{")

    code = main(["doctor", "--model", str(tmp_path)])

    assert code == 1
    assert "unreadable" in capsys.readouterr().out

