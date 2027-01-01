# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ and plain-AWQ round trips plus standalone execution for IQuest-Q1."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


ROOT = Path(__file__).parent / "fixtures" / "cleanroom" / "iquest_q1"
REPO = Path(__file__).resolve().parents[1]
IDS = torch.tensor([[3, 4, 5, 6, 7]])
# The fixture vocabulary is 64 tokens.  Two-token rows starting from every
# vocabulary id route to all 16 experts in each MoE layer, so the fallback=None
# plain-quantization test can require the complete supported-linear set.
CALIBRATION = [
    {"input_ids": [token, (token + 1) % 64], "attention_mask": [1, 1]}
    for token in range(64)
]


def _workspace(name: str) -> Path:
    root = REPO / ".pytest-artifacts"
    root.mkdir(exist_ok=True)
    path = root / f"iquest_q1_quant_{name}_{torch.initial_seed()}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir()
    return path


def _write_source(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(ROOT / name, directory / name)
    shutil.copyfile(ROOT / "weights.safetensors", directory / "model.safetensors")
    return directory


def _expected_packed() -> set[str]:
    expected = set()
    for layer in range(5):
        for projection in ("q", "k", "v", "out"):
            expected.add(f"model.layers.{layer}.self_attn.{projection}")
    for projection in ("gate", "up", "down"):
        expected.add(f"model.layers.0.mlp.{projection}")
    for layer in range(1, 5):
        for expert in range(16):
            for projection in ("gate", "up", "down"):
                expected.add(f"model.layers.{layer}.mlp.experts.{expert}.{projection}")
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
                sym=False,
                placement=PlacementConfig(device="cpu"),
                offload=OffloadConfig(enabled=False),
                fallback=None,
            ),
            BACKEND.AWQ_TORCH,
            AwqTorchLinear,
        ),
    ],
)
def test_quantization_round_trip_preserves_exclusions(
    method, quantization, backend, module_type
):
    workspace = _workspace(method)
    try:
        source = _write_source(workspace / "source")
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
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_self_attn_layernorm.weight",
            "model.layers.0.post_attn_layernorm.weight",
            "model.layers.0.post_feedforward_layernorm.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            "model.layers.0.self_attn.sink_key",
            "model.layers.1.mlp.router.weight",
            "model.token_embedding.weight",
            "lm_head.weight",
        ):
            assert name in excluded, name

        result = wrapper.quantize(
            CalibrationConfig(
                dataset=CALIBRATION,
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

        destination = workspace / "saved"
        wrapper.save(str(destination))
        assert list(destination.glob("*.safetensors"))
        assert not list(destination.glob("*.bin"))
        assert not list(destination.rglob("*.py"))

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
            logits = reloaded.model(input_ids=IDS, use_cache=False).logits
            assert torch.isfinite(logits).all()
            cached = reloaded.model.generate(
                input_ids=IDS,
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
            )
            uncached = reloaded.model.generate(
                input_ids=IDS,
                max_new_tokens=2,
                do_sample=False,
                use_cache=False,
            )
        assert cached.shape == uncached.shape == (1, 7)
        assert torch.equal(cached, uncached)
        assert _standalone_argmax(destination) == logits.argmax(-1).tolist()
    finally:
        shutil.rmtree(workspace, ignore_errors=True)



_STANDALONE_LOAD_BODY = textwrap.dedent(
    """
    import importlib.abc
    import json
    import sys
    from pathlib import Path

    class BlockFrameworks(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in {'transformers', 'gptqmodel'}:
                raise AssertionError(f'unexpected dependency: {fullname}')
            return None

    sys.meta_path.insert(0, BlockFrameworks())

    import torch
    from gptqmodel_torch import load_checkpoint

    checkpoint = Path(sys.argv[1])
    model = load_checkpoint(checkpoint, device="cpu", dtype=torch.float16)
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits
    assert torch.isfinite(logits).all()
    assert not any(name.split('.')[0] in {'transformers', 'gptqmodel'} for name in sys.modules)
    print(json.dumps(logits.argmax(-1).tolist()))
    """
)


def _standalone_argmax(checkpoint: Path) -> list[list[int]]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", _STANDALONE_LOAD_BODY, str(checkpoint)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
    return json.loads(result.stdout.strip().splitlines()[-1])

_STANDALONE_BODY = textwrap.dedent(
    """
    import importlib.abc
    import json
    import shutil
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
    fixture = Path("tests/fixtures/cleanroom/iquest_q1")
    source.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(fixture / name, source / name)
    shutil.copyfile(fixture / "weights.safetensors", source / "model.safetensors")
    ids = torch.tensor([[3, 4, 5, 6, 7]])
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
    print("WITHOUT_TRANSFORMERS_IQUEST_Q1_OK")
    """
)


def test_standalone_execution_without_transformers():
    workspace = _workspace("subprocess")
    try:
        source = workspace / "source"
        exported = workspace / "quantized"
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
        assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_IQUEST_Q1_OK" in result.stdout, (
            f"exit={result.returncode}\\nstdout:\\n{result.stdout[-4000:]}\\n"
            f"stderr:\\n{result.stderr[-4000:]}"
        )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
