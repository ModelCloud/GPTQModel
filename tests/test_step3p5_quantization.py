# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ and plain-AWQ round trips for the Step-3.5-Flash port."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


ROOT = Path(__file__).parent / "fixtures" / "cleanroom" / "step3p5"
REPO = Path(__file__).resolve().parents[1]
IDS = torch.tensor([[1, 8, 7, 12, 33, 9, 14], [1, 3, 24, 5, 6, 11, 22]])
MTP_LAYERS = (4, 5, 6)


def _write_tokenizer(directory: Path, vocab_size: int = 48) -> None:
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


def _write_source(directory: Path, *, mtp: bool) -> dict[str, torch.Tensor]:
    directory.mkdir(parents=True)
    payload = json.loads((ROOT / "hybrid.json").read_text())
    payload["model_type"] = "step3p5"
    payload["architectures"] = ["Step3p5ForCausalLM"]
    if mtp:
        payload["num_nextn_predict_layers"] = len(MTP_LAYERS)
    (directory / "config.json").write_text(json.dumps(payload))
    state = load_file(str(ROOT / "hybrid.weights.safetensors"))
    mtp_state = {}
    if mtp:
        for index in MTP_LAYERS:
            key = f"model.layers.{index}.eh_proj.weight"
            tensor = torch.full((16, 16), float(index), dtype=torch.float32)
            state[key] = tensor
            mtp_state[key] = tensor
    save_file(state, str(directory / "model.safetensors"))
    _write_tokenizer(directory)
    return mtp_state


def _expected_packed() -> set[str]:
    expected = set()
    for layer in range(4):
        for projection in ("q", "k", "v", "out"):
            expected.add(f"model.layers.{layer}.self_attn.{projection}")
    for projection in ("gate", "up", "down"):
        expected.add(f"model.layers.0.mlp.{projection}")
    for layer in (1, 2, 3):
        for expert in range(4):
            for projection in ("gate", "up", "down"):
                expected.add(
                    f"model.layers.{layer}.mlp.experts.{expert}.{projection}"
                )
        for projection in ("gate", "up", "down"):
            expected.add(
                f"model.layers.{layer}.mlp.shared_experts.{projection}"
            )
    return expected


def _packed_modules(model):
    return {
        name: module
        for name, module in model.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }


def _excluded_snapshot(model, packed: set[str]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.model.state_dict().items()
        if not any(name == owner or name.startswith(f"{owner}.") for owner in packed)
    }


def _assert_excluded(model, snapshot: dict[str, torch.Tensor]) -> None:
    state = model.model.state_dict()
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
def test_step3p5_quantization_round_trip_preserves_exclusions_and_mtp(
    tmp_path,
    method,
    quantization,
    backend,
    module_type,
):
    source = tmp_path / "source"
    mtp_state = _write_source(source, mtp=True)
    wrapper = GPTQModel.load(
        str(source),
        quantization=quantization,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=backend,
        attn=EagerAttn(),
    )
    expected = _expected_packed()
    excluded = _excluded_snapshot(wrapper, expected)
    for name in (
        "model.layers.1.mlp.router.weight",
        "model.layers.1.mlp.router_bias",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.gate.weight",
        "model.token_embedding.weight",
        "lm_head.weight",
    ):
        assert name in excluded, name

    result = wrapper.quantize(
        CalibrationConfig(
            dataset=_calibration(),
            batch_size=1,
            min_length=1,
        ),
        backend=backend,
    )
    assert set(result) == {method}
    assert len(result[method]) == len(expected)

    packed = _packed_modules(wrapper)
    assert set(packed) == expected
    assert {type(module) for module in packed.values()} == {module_type}
    for name, module in packed.items():
        assert module.qweight.numel() > 0, name
        assert module.qweight.dtype == torch.int32, name
        assert torch.isfinite(module.scales).all(), name
    _assert_excluded(wrapper, excluded)

    destination = tmp_path / f"{method}_saved"
    wrapper.save(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.glob("*.bin"))
    assert not list(destination.rglob("*.py"))
    saved = {}
    for shard in destination.glob("*.safetensors"):
        saved.update(load_file(str(shard)))
    for key, expected_tensor in mtp_state.items():
        assert key in saved, key
        assert saved[key].shape == expected_tensor.shape
        assert torch.equal(saved[key].float(), expected_tensor)

    reloaded = GPTQModel.load(
        str(destination),
        backend=backend,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    reloaded_packed = _packed_modules(reloaded)
    assert set(reloaded_packed) == expected
    assert {type(module) for module in reloaded_packed.values()} == {module_type}
    _assert_excluded(reloaded, excluded)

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


_STANDALONE_BODY = textwrap.dedent(
    """
    import importlib.abc
    import json
    import sys
    from pathlib import Path

    class BlockTransformers(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "transformers" or fullname.startswith("transformers."):
                raise ImportError(f"blocked {fullname}")
            return None

    sys.meta_path.insert(0, BlockTransformers())

    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from gptqmodel import BACKEND, CalibrationConfig, EagerAttn, GPTQModel
    from gptqmodel.quantization.config import OffloadConfig, GPTQConfig

    source = Path(sys.argv[1])
    exported = Path(sys.argv[2])
    source.mkdir(parents=True, exist_ok=True)
    payload = json.loads(
        (Path("tests/fixtures/cleanroom/step3p5/hybrid.json")).read_text()
    )
    payload["model_type"] = "step3p5"
    payload["architectures"] = ["Step3p5ForCausalLM"]
    (source / "config.json").write_text(json.dumps(payload))
    weights = Path("tests/fixtures/cleanroom/step3p5/hybrid.weights.safetensors")
    (source / "model.safetensors").write_bytes(weights.read_bytes())
    tokenizer = Tokenizer(
        WordLevel({str(index): index for index in range(48)}, unk_token="0")
    )
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(
        json.dumps({
            "tokenizer_class": "TokenizersBackend",
            "unk_token": "0",
            "pad_token": "0",
        })
    )
    ids = torch.tensor([[1, 8, 7, 12, 33, 9, 14]])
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
        attn=EagerAttn(),
    )
    with torch.inference_mode():
        logits = wrapper.model(input_ids=ids, use_cache=False).logits
        assert torch.isfinite(logits).all()
        generated = wrapper.model.generate(
            input_ids=ids, max_new_tokens=2, do_sample=False
        )
    assert generated.shape == (1, ids.shape[1] + 2)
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
    print("WITHOUT_TRANSFORMERS_STEP3P5_OK")
    """
)


def test_standalone_execution_without_transformers(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    source = tmp_path / "source"
    exported = tmp_path / "quantized"
    result = subprocess.run(
        [sys.executable, "-c", _STANDALONE_BODY, str(source), str(exported)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_STEP3P5_OK" in result.stdout, (
        f"exit={result.returncode}\\nstdout:\\n{result.stdout[-4000:]}\\n"
        f"stderr:\\n{result.stderr[-4000:]}"
    )
