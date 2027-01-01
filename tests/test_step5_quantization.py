# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ and plain-AWQ round trips for the Step-5 Preview port."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.ports.step5 import (
    Step5Config,
    Step5ForCausalLM,
    Step5ForConditionalGeneration,
    Step5TextConfig,
    Step5VisionConfig,
)
from gptqmodel.models.ports.step5.checkpoint import step5_checkpoint_key_for_save
from gptqmodel.models.ports.step5.modeling_step5 import Step5Attn
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


REPO = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = REPO / ".step5-test-artifacts"
IDS = torch.tensor(
    [
        [3, 8, 7, 12, 33, 9, 14, 5, 6, 11, 22, 3],
        [4, 9, 10, 13, 34, 15, 16, 17, 18, 19, 20, 4],
    ]
)


@pytest.fixture
def artifact_dir():
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    directory = ARTIFACT_ROOT / uuid.uuid4().hex
    directory.mkdir()
    yield directory
    shutil.rmtree(directory, ignore_errors=True)
    try:
        ARTIFACT_ROOT.rmdir()
    except OSError:
        pass


def _write_tokenizer(directory: Path, vocab_size: int = 64) -> None:
    backend = Tokenizer(
        WordLevel(
            {str(index): index for index in range(vocab_size)},
            unk_token="0",
        )
    )
    backend.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "TokenizersBackend",
                "unk_token": "0",
                "pad_token": "0",
            }
        )
    )


def _text_payload():
    return {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
        "num_attention_heads": 4,
        "num_attention_groups": 2,
        "head_dim": 8,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_intermediate_size": 16,
        "share_expert_dim": 16,
        "max_position_embeddings": 128,
        "sliding_window": 8,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "full_attention",
        ],
        "moe_layer_list": [1],
        "moe_layers_enum": "1",
        "rope_theta": 10000.0,
        "partial_rotary_factors": [1.0, 0.5, 0.5],
        "swiglu_limits": 7.0,
        "swiglu_limits_shared": 7.0,
        "sparse_config": {
            "enabled": True,
            "proxy_dim": 16,
            "sparse_indexer_rope_dim": 8,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 2,
            "topk": 2,
            "region_block_size": 8,
            "apply_to_layer_types": ["full_attention"],
        },
        "pad_token_id": 0,
        "bos_token_id": 0,
        "eos_token_id": [1, 2],
        "tie_word_embeddings": False,
    }


def _released_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    released = {}
    for canonical, tensor in model.state_dict().items():
        key = step5_checkpoint_key_for_save(canonical)
        assert key not in released, key
        released[key] = tensor.detach().clone()
    return released


def _write_source(directory: Path, *, multimodal: bool) -> dict[str, torch.Tensor]:
    directory.mkdir(parents=True)
    torch.manual_seed(17)
    if multimodal:
        text = Step5TextConfig(**_text_payload())
        vision = Step5VisionConfig(
            width=16,
            layers=1,
            heads=2,
            num_channels=3,
            image_size=16,
            patch_size=4,
            mlp_ratio=2.0,
            use_cls_token=False,
            use_ln_pre=True,
            use_ln_post=False,
            use_abs_posemb=True,
            use_rope2d=True,
            ls_init_value=0.1,
        )
        config = Step5Config(
            text_config=text,
            vision_config=vision,
            image_token_id=60,
            image_token_len=1,
            patch_token_len=1,
            projector_bias=False,
            vision_select_layer=-1,
            architectures=["Step5ForConditionalGeneration"],
        )
        model = Step5ForConditionalGeneration(config).eval()
    else:
        config = Step5TextConfig(
            **_text_payload(), architectures=["Step5ForCausalLM"]
        )
        model = Step5ForCausalLM(config).eval()

    state = _released_state(model)
    prediction_key = "model.layers.2.self_attn.q_proj.weight"
    state[prediction_key] = torch.full((32, 32), 0.25, dtype=torch.bfloat16)
    (directory / "config.json").write_text(json.dumps(config.to_dict()))
    save_file(state, str(directory / "model.safetensors"))
    _write_tokenizer(directory)
    return state


def _expected_packed() -> set[str]:
    expected = set()
    for layer in range(2):
        for projection in ("q", "k", "v", "out"):
            expected.add(f"model.layers.{layer}.self_attn.{projection}")
    for projection in ("gate", "up", "down"):
        expected.add(f"model.layers.0.mlp.{projection}")
        expected.add(f"model.layers.1.mlp.shared_experts.{projection}")
        for expert in range(4):
            expected.add(
                f"model.layers.1.mlp.experts.{expert}.{projection}"
            )
    return expected


def _packed_modules(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }


def _under(name: str, owner: str) -> bool:
    return name == owner or name.startswith(f"{owner}.")


def _excluded_snapshot(model, packed: set[str]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not any(_under(name, owner) for owner in packed)
    }


def _assert_excluded(model, snapshot: dict[str, torch.Tensor]) -> None:
    state = model.state_dict()
    for name, expected in snapshot.items():
        assert name in state, name
        torch.testing.assert_close(state[name], expected, atol=0.0, rtol=0.0)


def _calibration():
    return [
        {
            "input_ids": row.tolist(),
            "attention_mask": [1] * len(row),
        }
        for row in IDS
    ]


def _saved_tensors(directory: Path) -> dict[str, torch.Tensor]:
    saved = {}
    for shard in directory.glob("*.safetensors"):
        saved.update(load_file(str(shard)))
    return saved


@pytest.mark.parametrize(
    ("method", "quantize_config", "backend", "module_type"),
    [
        (
            "gptq",
            GPTQConfig(
                bits=4,
                group_size=16,
                placement=PlacementConfig(device="cpu"),
                offload=OffloadConfig(enabled=False),
                fallback=None,
            ),
            BACKEND.TORCH,
            TorchLinear,
        ),
        (
            "awq",
            AWQConfig(
                bits=4,
                group_size=16,
                placement=PlacementConfig(device="cpu"),
                offload=OffloadConfig(enabled=False),
                fallback=None,
            ),
            BACKEND.AWQ_TORCH,
            AwqTorchLinear,
        ),
    ],
)
def test_step5_text_quantization_round_trip_preserves_exclusions_and_mtp(
    artifact_dir,
    method,
    quantization,
    backend,
    module_type,
    monkeypatch,
):
    source = artifact_dir / "source"
    source_state = _write_source(source, multimodal=False)
    wrapper = GPTQModel.load(
        str(source),
        quantization=quantization,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=backend,
        attn=EagerAttn(),
    )
    expected = _expected_packed()
    excluded = _excluded_snapshot(wrapper.model, expected)
    for name in (
        "model.layers.1.mlp.router.weight",
        "model.layers.1.mlp.router.bias",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.gate.weight",
        "model.layers.1.self_attn.indexer.q_norm.weight",
        "model.layers.1.self_attn.ssmax_s",
        "model.token_embedding.weight",
        "lm_head.weight",
    ):
        assert name in excluded, name

    replay_widths = set()
    attention_forward = Step5Attn.forward

    def record_replay(self, hidden_states, **kwargs):
        cos, _ = kwargs["position_embeddings"]
        replay_widths.add((self.layer_idx, cos.shape[-1]))
        return attention_forward(self, hidden_states, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Step5Attn, "forward", record_replay)
        result = wrapper.quantize(
            CalibrationConfig(
                dataset=_calibration(),
                batch_size=1,
                min_length=1,
            ),
            backend=backend,
        )
    assert replay_widths == {(0, 8), (1, 4)}
    assert set(result) == {method}
    assert len(result[method]) == len(expected)

    packed = _packed_modules(wrapper.model)
    assert set(packed) == expected
    assert {type(module) for module in packed.values()} == {module_type}
    for name, module in packed.items():
        assert module.qweight.numel() > 0, name
        assert module.qweight.dtype == torch.int32, name
        assert torch.isfinite(module.scales).all(), name
    _assert_excluded(wrapper.model, excluded)

    before_save = {
        name: tensor.detach().clone()
        for name, tensor in wrapper.model.state_dict().items()
    }
    destination = artifact_dir / f"{method}_saved"
    wrapper.save(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.glob("*.bin"))
    assert not list(destination.rglob("*.py"))
    saved = _saved_tensors(destination)
    prediction_key = "model.layers.2.self_attn.q_proj.weight"
    assert prediction_key in saved
    assert saved[prediction_key].shape == (32, 32)
    assert saved[prediction_key].dtype == source_state[prediction_key].dtype
    assert torch.equal(saved[prediction_key], source_state[prediction_key])
    if method == "gptq":
        config = json.loads((destination / "config.json").read_text())
        assert config["quantization_config"]["modules_in_block_to_quantize"] == [sorted(expected)]

    reloaded = GPTQModel.load(
        str(destination),
        backend=backend,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    reloaded_packed = _packed_modules(reloaded.model)
    assert set(reloaded_packed) == expected
    assert {type(module) for module in reloaded_packed.values()} == {module_type}
    _assert_excluded(reloaded.model, excluded)

    after_reload = reloaded.model.state_dict()
    assert set(after_reload) == set(before_save)
    for name, expected_tensor in before_save.items():
        torch.testing.assert_close(after_reload[name], expected_tensor, atol=0.0, rtol=0.0)

    with torch.inference_mode():
        logits = reloaded.model(input_ids=IDS[:1], use_cache=False).logits
        assert torch.isfinite(logits).all()
        cached = reloaded.model.generate(
            input_ids=IDS[:1],
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
        )
        uncached = reloaded.model.generate(
            input_ids=IDS[:1],
            max_new_tokens=3,
            do_sample=False,
            use_cache=False,
        )
    assert cached.shape == uncached.shape == (1, IDS.shape[1] + 3)
    assert torch.equal(cached, uncached)

    if method == "gptq":
        # The preceding port exported packed dense and shared linears with
        # released projection names, including every packed auxiliary tensor.
        aliases = {
            "model.layers.0.self_attn.q": "model.layers.0.self_attn.q_proj",
            "model.layers.0.mlp.gate": "model.layers.0.mlp.gate_proj",
            "model.layers.1.mlp.shared_experts.up": "model.layers.1.share_expert.up_proj",
        }
        legacy = artifact_dir / "legacy"
        shutil.copytree(destination, legacy)
        shard, = legacy.glob("*.safetensors")
        renamed = {}
        for key, tensor in saved.items():
            owner, _, leaf = key.rpartition(".")
            renamed[f"{aliases.get(owner, owner)}.{leaf}"] = tensor
        save_file(renamed, str(shard), metadata={"format": "pt"})
        config["quantization_config"]["modules_in_block_to_quantize"] = [
            sorted(aliases.get(name, name) for name in expected)
        ]
        (legacy / "config.json").write_text(json.dumps(config))
        legacy_model = GPTQModel.load(
            str(legacy), backend=backend, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
        )
        assert set(_packed_modules(legacy_model.model)) == expected
        with torch.inference_mode():
            legacy_logits = legacy_model.model(input_ids=IDS[:1], use_cache=False).logits
        torch.testing.assert_close(legacy_logits, logits, rtol=0, atol=0)


def test_step5_multimodal_quantization_preserves_vision_projector_and_mtp(
    artifact_dir,
):
    source = artifact_dir / "source_vl"
    _write_source(source, multimodal=True)
    wrapper = GPTQModel.load(
        str(source),
        quantization=GPTQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=False),
            fallback=None,
        ),
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.TORCH,
        attn=EagerAttn(),
    )
    expected = _expected_packed()
    excluded = _excluded_snapshot(wrapper.model, expected)
    for name in (
        "vision_model.patch_embedding.weight",
        "vision_model.patch_layernorm.weight",
        "vision_model.position_embedding",
        "vision_model.layers.0.self_attn.fused_qkv.weight",
        "vision_model.layers.0.mlp.up.weight",
        "vision_model.downsample.0.weight",
        "modality_projector.weight",
        "model.token_embedding.weight",
        "lm_head.weight",
        "model.layers.1.mlp.router.weight",
        "model.layers.1.self_attn.ssmax_s",
    ):
        assert name in excluded, name

    wrapper.quantize(
        CalibrationConfig(
            dataset=_calibration(),
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    packed = _packed_modules(wrapper.model)
    assert set(packed) == expected
    _assert_excluded(wrapper.model, excluded)

    destination = artifact_dir / "vl_saved"
    wrapper.save(str(destination))
    assert not list(destination.rglob("*.py"))
    saved = _saved_tensors(destination)
    for key in (
        "vision_model.patch_embedding.weight",
        "vision_model.patch_layernorm.weight",
        "vision_model.position_embedding",
        "vision_model.layers.0.self_attn.fused_qkv.weight",
        "vision_model.layers.0.self_attn.out.weight",
        "vision_model.layers.0.mlp.up.weight",
        "vision_model.downsample.0.weight",
        "vision_model.downsample.1.weight",
        "modality_projector.weight",
        "model.token_embedding.weight",
        "model.final_layernorm.weight",
        "lm_head.weight",
        "model.layers.2.self_attn.q_proj.weight",
    ):
        assert key in saved, key
    assert saved["model.layers.2.self_attn.q_proj.weight"].shape == (32, 32)
    assert saved["model.layers.2.self_attn.q_proj.weight"].dtype == torch.bfloat16

    reloaded = GPTQModel.load(
        str(destination),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    assert set(_packed_modules(reloaded.model)) == expected
    _assert_excluded(reloaded.model, excluded)

    with torch.inference_mode():
        output = reloaded.model(
            input_ids=IDS[:1], use_cache=False, output_router_logits=True
        )
        assert torch.isfinite(output.logits).all()
        assert len(output.router_logits) == 1
        assert output.router_logits[0].shape == (IDS.shape[1], 4)
        cached = reloaded.model.generate(
            input_ids=IDS[:1],
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
        )
        uncached = reloaded.model.generate(
            input_ids=IDS[:1],
            max_new_tokens=2,
            do_sample=False,
            use_cache=False,
        )
    assert cached.shape == uncached.shape == (1, IDS.shape[1] + 2)
    assert torch.equal(cached, uncached)


_STANDALONE_BODY = textwrap.dedent(
    """
    import importlib.abc
    import sys
    from pathlib import Path

    class BlockTransformers(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "transformers" or fullname.startswith("transformers."):
                raise ImportError(f"blocked {fullname}")
            return None

    sys.meta_path.insert(0, BlockTransformers())

    import torch
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization.config import OffloadConfig, GPTQConfig

    source = Path(sys.argv[1])
    exported = Path(sys.argv[2])
    ids = torch.tensor([[3, 8, 7, 12, 33, 9, 14]])
    wrapper = GPTQModel.load(
        str(source),
        quantization=GPTQConfig(
            bits=4,
            group_size=16,
            device="cpu",
            offload=OffloadConfig(enabled=False),
            fallback=None,
        ),
        dtype=torch.float16,
        backend=BACKEND.TORCH,
        attn_implementation="eager",
    )
    with torch.inference_mode():
        logits = wrapper.model(input_ids=ids, use_cache=False).logits
        assert torch.isfinite(logits).all()
    wrapper.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": ids[0].tolist(),
                    "attention_mask": [1] * ids.shape[1],
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    wrapper.save(str(exported))
    reloaded = GPTQModel.load(
        str(exported),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.float16,
    )
    with torch.inference_mode():
        logits = reloaded.model(input_ids=ids, use_cache=False).logits
        assert torch.isfinite(logits).all()
    assert not any(
        name == "transformers" or name.startswith("transformers.")
        for name in sys.modules
    )
    print("WITHOUT_TRANSFORMERS_STEP5_OK")
    """
)


def test_standalone_execution_without_transformers(artifact_dir):
    source = artifact_dir / "standalone_source"
    exported = artifact_dir / "standalone_quantized"
    _write_source(source, multimodal=False)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", _STANDALONE_BODY, str(source), str(exported)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_STEP5_OK" in result.stdout, (
        f"exit={result.returncode}\\nstdout:\\n{result.stdout[-4000:]}\\n"
        f"stderr:\\n{result.stderr[-4000:]}"
    )
