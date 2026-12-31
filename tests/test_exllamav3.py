# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import struct

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import (
    reconstruction_error_metrics,
)
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear, _codebook_lut
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    AutoModuleDecoderConfig,
    EXL3Config,
    QuantizeConfig,
)
from gptqmodel.utils.exllamav3 import (
    build_exllamav3_tensor_storage,
    replace_exllamav3_placeholders,
)
from gptqmodel.utils.model_dequant import detect_format


@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_exllamav3_torch_codebook_matches_native_half_law_all_states(codebook):
    # Independent scalar law from quant/codebook.cuh: __hadd or __hfma,
    # then __half2float. Python double exactly represents these operands.
    def half_from_bits(bits):
        return struct.unpack("<e", struct.pack("<H", bits))[0]

    def native_value(state):
        if codebook == "mul1":
            raw = (state * 0x83DCD12D) & 0xFFFFFFFF
            byte_sum = sum((raw >> shift) & 0xFF for shift in (0, 8, 16, 24))
            value = (half_from_bits(0x6400 + byte_sum) * half_from_bits(0x1EEE)
                     + half_from_bits(0xC931))
        else:
            multiplier, offset = ((89226354, 64248484) if codebook == "3inst"
                                  else (0xCBAC1FED, 0))
            raw = (state * multiplier + offset) & 0xFFFFFFFF
            raw = 0x3B603B60 ^ (raw & 0x8FFF8FFF)
            value = half_from_bits(raw & 0xFFFF) + half_from_bits(raw >> 16)
        return struct.unpack("<e", struct.pack("<e", value))[0]

    expected = torch.tensor([native_value(state) for state in range(65536)],
                            dtype=torch.float32, device="cpu")
    actual = _codebook_lut(codebook, "cpu", None)
    assert actual.dtype == torch.float32
    assert actual.shape == (65536,)
    # Compare float32 bits too: native signed zeros are part of the format.
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_exllamav3_fractional_bits_fail_closed_instead_of_flooring():
    with pytest.raises(ValueError, match="not an integer trellis width"):
        QuantizeConfig(
            method=METHOD.EXL3,
            format=FORMAT.EXL3,
            bits=2.25,
        )


def test_exllamav3_reconstruction_metrics_retain_bounded_tile_diagnostics():
    reference = torch.ones((32, 32), dtype=torch.float32)
    error = torch.zeros_like(reference)
    error[:16, :16] = 2.0

    metrics = reconstruction_error_metrics(error, reference, worst_tiles=2)

    assert metrics["domain"] == "regularized_exl3_search_space"
    assert metrics["element_count"] == 1024
    assert metrics["error_sum_sq"] == pytest.approx(1024.0)
    assert metrics["reference_sum_sq"] == pytest.approx(1024.0)
    assert metrics["mse"] == pytest.approx(1.0)
    assert metrics["nmse"] == pytest.approx(1.0)
    assert metrics["relative_frobenius"] == pytest.approx(1.0)
    assert metrics["tile_count"] == 4
    assert metrics["tile_sse_max"] == pytest.approx(1024.0)
    assert metrics["worst_tiles"][0] == {"row": 0, "column": 0, "sse": 1024.0}


def test_exllamav3_integer_and_dynamic_bits_round_trip():
    cfg = QuantizeConfig(
        method=METHOD.EXL3,
        format=FORMAT.EXL3,
        bits=2.0,
        head_bits=4.0,
        out_scales="always",
        codebook="mul1",
        dynamic={r"^model\.layers\.0\.mlp\.experts\.7\.": {"bits": 3.0}},
    )

    assert isinstance(cfg, EXL3Config)
    assert cfg.method == METHOD.EXL3
    assert cfg.format == FORMAT.EXL3
    assert cfg.runtime_bits == 2
    assert cfg.uses_weight_only_lifecycle() is False
    assert cfg.requires_calibration_dataset() is True

    payload = cfg.to_dict()
    assert payload["bits"] == 2.0
    assert payload["head_bits"] == 4.0
    assert payload["out_scales"] == "always"
    assert payload["codebook"] == "mul1"

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, EXL3Config)
    assert reloaded.bits == 2.0
    assert reloaded.head_bits == 4.0
    assert reloaded.out_scales == "always"
    assert reloaded.codebook == "mul1"
    assert reloaded.runtime_bits == 2
    assert (
        reloaded.dynamic_get(
            "model.layers.0.mlp.experts.7.gate_proj", "bits", reloaded.bits
        )
        == 3.0
    )


def test_exllamav3_config_serialization_omits_machine_local_execution_state():
    provenance = {
        "family_join": {
            "schema_version": 1,
            "inventory_sha256": "a" * 64,
        }
    }
    cfg = EXL3Config(
        bits=3.0,
        offload=OffloadConfig(enabled=True, path='/private/quant/offload'),
        pack_impl="gpu",
        wait_for_submodule_finalizers=True,
        auto_forward_data_parallel=False,
        dense_vram_strategy="balanced",
        dense_vram_strategy_devices=["cuda:0", "cuda:1"],
        moe_vram_strategy="balanced",
        moe_vram_strategy_devices=["cuda:0", "cuda:1"],
        meta={
            "ds4rt_error_ledger": provenance,
            "quantizer": "gptqmodel-pinned",
        },
    )

    payload = cfg.to_dict()
    assert payload["meta"]["ds4rt_error_ledger"] == provenance
    assert payload["meta"]["quantizer"] == "gptqmodel-pinned"
    assert not {
        "offload_to_disk",
        "offload_to_disk_path",
        "pack_impl",
        "gc_mode",
        "wait_for_submodule_finalizers",
        "auto_forward_data_parallel",
        "dense_vram_strategy",
        "dense_vram_strategy_devices",
        "moe_vram_strategy",
        "moe_vram_strategy_devices",
        "weight_only",
    }.intersection(payload["meta"])


@pytest.mark.parametrize(
    "make_config",
    [
        lambda meta: EXL3Config(bits=3.0, meta=meta),
        lambda meta: QuantizeConfig(bits=4, group_size=128, meta=meta),
    ],
    ids=["exl3", "gptq"],
)
def test_retired_ds4rt_meta_keys_warn_once_and_are_not_saved(monkeypatch, make_config):
    import gptqmodel.quantization.config as config_module

    class _RecordingLog:
        def __init__(self, inner):
            self.inner = inner
            self.warnings = []

        def warn(self, message, *args, **kwargs):
            self.warnings.append(message)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    recorder = _RecordingLog(config_module.log)
    monkeypatch.setattr(config_module, "log", recorder)
    monkeypatch.setattr(config_module, "_WARNED_RETIRED_META_KEYS", set(), raising=False)

    def retired_meta():
        return {
            "ds4rt_error_ledger": {
                "family_join": {"source_revision": "test"},
                "run": {
                    "projection_checkpoint": {"root": "/tmp/projections"},
                    "projection_checkpoint_seed": {"files": []},
                    "remote_workers": {"token_env": "UNUSED"},
                },
            },
            "ds4rt_inline_mixed": {"namespace": "base"},
            "ds4rt_inline_mixed_by_namespace": {"base": {}},
            "quantizer": "gptqmodel-pinned",
        }

    meta = retired_meta()
    cfg = make_config(meta)
    make_config(retired_meta())

    retired = {
        "meta.ds4rt_error_ledger.run.projection_checkpoint_seed",
        "meta.ds4rt_error_ledger.run.remote_workers",
        "meta.ds4rt_inline_mixed",
        "meta.ds4rt_inline_mixed_by_namespace",
    }
    warned = [
        name
        for message in recorder.warnings
        for name in retired
        if f"`{name}` is retired and has no effect" in message
    ]
    # Two configs carrying the same switches warn once per switch.
    assert sorted(warned) == sorted(retired)

    saved = cfg.to_dict()["meta"]
    assert "ds4rt_inline_mixed" not in saved
    assert "ds4rt_inline_mixed_by_namespace" not in saved
    # Only the retired nested switches leave the provenance; their siblings stay.
    assert saved["ds4rt_error_ledger"] == {
        "family_join": {"source_revision": "test"},
        "run": {"projection_checkpoint": {"root": "/tmp/projections"}},
    }
    assert saved["quantizer"] == "gptqmodel-pinned"
    # The live config keeps what the caller passed.
    assert cfg.meta == retired_meta()
    assert meta == retired_meta()

    recorder.warnings.clear()
    make_config({"ds4rt_error_ledger": {"run": {}}, "quantizer": "x"})
    assert not [message for message in recorder.warnings if "is retired" in message]


def test_exllamav3_config_accepts_and_round_trips_auto_module_decoder():
    cfg = EXL3Config(
        bits=2.0,
        preprocessors=[AutoModuleDecoderConfig(target_dtype=torch.bfloat16)],
    )

    assert len(cfg.preprocessors) == 1
    assert isinstance(cfg.preprocessors[0], AutoModuleDecoderConfig)
    assert cfg.preprocessors[0].target_dtype is torch.bfloat16

    reloaded = QuantizeConfig.from_quant_config(cfg.to_dict())
    assert isinstance(reloaded, EXL3Config)
    assert len(reloaded.preprocessors) == 1
    assert isinstance(reloaded.preprocessors[0], AutoModuleDecoderConfig)
    assert reloaded.preprocessors[0].target_dtype is torch.bfloat16


def test_exllamav3_serializes_standard_bits_as_json_integer():
    cfg = EXL3Config(bits=2.0, head_bits=3.0)

    payload = cfg.to_dict()

    assert payload["bits"] == 2
    assert type(payload["bits"]) is int
    assert payload["head_bits"] == 3
    assert type(payload["head_bits"]) is int


def test_exllamav3_module_include_is_retired_and_ignored(monkeypatch):
    import gptqmodel.quantization.config as config_module

    class _RecordingLog:
        def __init__(self, inner):
            self.inner = inner
            self.warnings = []

        def warn(self, message, *args, **kwargs):
            self.warnings.append(message)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    recorder = _RecordingLog(config_module.log)
    monkeypatch.setattr(config_module, "log", recorder)
    monkeypatch.setattr(config_module, "_WARNED_RETIRED_EXL3_FIELDS", set(), raising=False)

    routed_expert_pattern = (
        r"^model\.layers\.\d+\.mlp\.experts\.\d+\."
        r"(?:gate_proj|up_proj|down_proj)$"
    )
    cfg = EXL3Config(bits=2.0, module_include=[routed_expert_pattern])

    # Keep the value on the object so the quantize-time guard can reject it.
    assert cfg.module_include == [routed_expert_pattern]
    assert "module_include" not in cfg.to_dict()
    assert sum("`module_include` is retired" in message for message in recorder.warnings) == 1

    # A checkpoint written while the allowlist was live still loads; a re-save drops it.
    legacy = EXL3Config(bits=2.0).to_dict()
    legacy["module_include"] = [routed_expert_pattern]
    reloaded = QuantizeConfig.from_quant_config(legacy)

    assert isinstance(reloaded, EXL3Config)
    assert reloaded.module_include == [routed_expert_pattern]
    assert "module_include" not in reloaded.to_dict()
    assert sum("`module_include` is retired" in message for message in recorder.warnings) == 1


def test_exllamav3_module_include_rejected_at_quantize_setup():
    from gptqmodel.looper.exllamav3_processor import (
        EXL3Processor,
        clone_exllamav3_config_for_module,
    )

    pattern = r"^model\.layers\.\d+\.mlp\.experts\.\d+\.gate_proj$"
    cfg = EXL3Config(bits=2.0, module_include=[pattern])
    message = "EXL3Config.module_include was retired"

    with pytest.raises(ValueError, match=message):
        EXL3Processor(None, cfg, None)

    with pytest.raises(ValueError, match=message):
        clone_exllamav3_config_for_module(
            cfg, "model.layers.0.mlp.experts.0.gate_proj"
        )


def test_exllamav3_dynamic_negative_rule_replaces_module_include_allowlist():
    rule = r"-:^(?!model\.layers\.\d+\.mlp\.experts\.).*"
    cfg = EXL3Config(bits=2, dynamic={rule: {}})

    included = [
        "model.layers.7.mlp.experts.31.gate_proj",
        "model.layers.42.mlp.experts.255.down_proj",
    ]
    excluded = [
        "model.layers.7.mlp.shared_experts.gate_proj",
        "model.layers.7.self_attn.q_a_proj",
        "lm_head",
    ]

    for name in included:
        assert cfg.dynamic_get(name) is not False
        assert cfg.resolve_module_config(name).excluded is False
    for name in excluded:
        assert cfg.dynamic_get(name) is False
        assert cfg.resolve_module_config(name).excluded is True


def test_exllamav3_rejects_fractional_bits():
    """The default mcg codebook accepts integer rates only."""

    for bits in (2.5, 2.25, 3.5):
        with pytest.raises(ValueError, match="not an integer trellis width"):
            EXL3Config(bits=bits)

    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=3, head_bits=4.5)

    with pytest.raises(ValueError, match="not an integer trellis width"):
        EXL3Config(bits=3, dynamic={"model.layers.0.mlp.down_proj": {"bits": 2.5}})


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=True)


def test_replace_exllamav3_placeholders_uses_tensor_storage_metadata():
    model = _TinyModel()
    tensor_storage = {
        "proj": {
            "stored_tensors": {
                "proj.trellis": {"shape": [1, 1, 32], "torch_dtype": "int16"},
                "proj.suh": {"shape": [16], "torch_dtype": "float16"},
                "proj.svh": {"shape": [16], "torch_dtype": "float16"},
                "proj.bias": {"shape": [16], "torch_dtype": "float16"},
                "proj.mul1": {"shape": [], "torch_dtype": "int32"},
            },
            "quant_format": "exl3",
            "bits_per_weight": 2,
        }
    }

    replace_exllamav3_placeholders(
        model=model,
        module_names=["proj"],
        tensor_storage=tensor_storage,
    )

    assert isinstance(model.proj, ExllamaV3Linear)
    assert model.proj.trellis.device.type == "meta"
    assert tuple(model.proj.trellis.shape) == (1, 1, 32)
    assert model.proj.suh.dtype == torch.float16
    assert model.proj.svh.dtype == torch.float16
    assert model.proj.bias.dtype == torch.float16
    assert model.proj.mul1.dtype == torch.int32


def test_replace_exllamav3_placeholders_supports_torch_reference_kernel():
    model = _TinyModel()
    tensor_storage = {
        "proj": {
            "stored_tensors": {
                "proj.trellis": {"shape": [1, 1, 32], "torch_dtype": "int16"},
                "proj.suh": {"shape": [16], "torch_dtype": "float16"},
                "proj.svh": {"shape": [16], "torch_dtype": "float16"},
            },
            "quant_format": "exl3",
            "bits_per_weight": 2,
        }
    }

    replace_exllamav3_placeholders(
        model=model,
        module_names=["proj"],
        tensor_storage=tensor_storage,
        module_cls=ExllamaV3TorchLinear,
    )

    assert isinstance(model.proj, ExllamaV3TorchLinear)
    assert build_exllamav3_tensor_storage(model)["proj"]["quant_format"] == "exl3"


@pytest.mark.parametrize("module_cls", [ExllamaV3Linear, ExllamaV3TorchLinear])
def test_exllamav3_modules_support_recursive_to_empty(module_cls):
    module = module_cls.from_tensors(
        in_features=16,
        out_features=16,
        name="proj",
        tensors={
            "trellis": torch.zeros((1, 1, 32), dtype=torch.int16),
            "suh": torch.zeros(16, dtype=torch.float16),
            "svh": torch.zeros(16, dtype=torch.float16),
        },
    )

    module.to_empty(device=torch.device("meta"), recurse=True)

    assert module.trellis.device.type == "meta"
    assert module.suh.device.type == "meta"
    assert module.svh.device.type == "meta"


def test_detect_format_identifies_exllamav3(tmp_path):
    shard_path = tmp_path / "model.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                (1, 1, 32), dtype=torch.int16
            ),
            "model.layers.0.self_attn.q_proj.suh": torch.zeros(
                (16,), dtype=torch.float16
            ),
            "model.layers.0.self_attn.q_proj.svh": torch.zeros(
                (16,), dtype=torch.float16
            ),
        },
        str(shard_path),
    )

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "exl3",
                    "format": "exl3",
                }
            }
        ),
        encoding="utf-8",
    )

    detected = detect_format(
        tmp_path, json.loads(config_path.read_text(encoding="utf-8"))
    )
    assert detected == "exl3"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_exllamav3_torch_rocm_forward_runs_and_matches_oracle(dtype):
    """Hardware test: the AUTO ROCm backend (EXL3_TORCH) must actually forward.

    On gfx1201 this failed before the Hadamard dtype fix: ``_forward_eager``
    casts activations to FP16 while the cached Hadamard matrix was FP32, so
    ``torch.matmul`` raised ``c10::Half != float`` at the first forward.
    """

    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("ROCm GPU required")

    from test_exllamav3_cpu import _independent_weight_oracle, _pack_symbols, _relative_l2

    in_features, out_features = 384, 256
    generator = torch.Generator().manual_seed(17 if dtype is torch.float16 else 29)
    symbols = torch.randint(
        0,
        1 << 4,
        (in_features // 16, out_features // 16, 256),
        dtype=torch.int64,
        generator=generator,
    )
    module = ExllamaV3TorchLinear.from_tensors(
        in_features=in_features,
        out_features=out_features,
        name="rocm_forward",
        tensors={
            "trellis": _pack_symbols(symbols, 4),
            "suh": (torch.rand(in_features, generator=generator) * 0.02 + 0.001).to(torch.float16),
            "svh": (torch.rand(out_features, generator=generator) * 0.02 + 0.001).to(torch.float16),
            "bias": torch.randn(out_features, generator=generator, dtype=torch.float16) * 0.01,
        },
    ).eval()
    module = module.to(device="cuda", dtype=torch.float16)

    x = torch.randn(7, in_features, dtype=dtype, generator=generator).cuda()
    with torch.inference_mode():
        actual = module(x)
        repeated = module(x)

    expected = x.double().cpu() @ _independent_weight_oracle(
        symbols, 4, module.suh.cpu(), module.svh.cpu()
    ) + module.bias.double().cpu()

    assert actual.dtype == dtype
    torch.testing.assert_close(repeated, actual)
    assert _relative_l2(actual.cpu(), expected) <= 2e-3
    assert _relative_l2(actual.cpu(), expected.to(dtype)) <= 2e-3
