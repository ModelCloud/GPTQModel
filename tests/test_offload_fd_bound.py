# SPDX-License-Identifier: Apache-2.0
"""Disk offload must not keep one open mapping per quantized module."""

import mmap
import os
from pathlib import Path

import pytest
import torch
from test_tiny_moe_quant_smoke import _build_calibration_dataset, _build_local_tokenizer
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeConfig
from gptqmodel.quantization.config import ExpertsRoutingOverride, MoEConfig, RTNConfig
from gptqmodel.utils import offload as offload_utils


try:
    import resource
except ImportError:  # Windows has no POSIX resource limits.
    resource = None


# Two layers of 64 experts are 384 quantized projections. Without an untracked
# mmap that is one descriptor per projection; the bound leaves room for the
# model/tokenizer and the few non-quantized base modules.
OFFLOAD_FD_BOUND = 64


def _untracked_mmap_supported() -> bool:
    """Whether ``mmap`` accepts ``trackfd=False`` (Python 3.13+)."""

    try:
        mapping = mmap.mmap(-1, 1, trackfd=False)
    except (TypeError, ValueError):
        return False
    mapping.close()
    return True


TRACKFD_SUPPORTED = _untracked_mmap_supported()


def _file_backed_fd_count(offload_dir: Path) -> int:
    return _fd_count_under(offload_dir, suffix="filebacked.safetensors")


def _fd_count_under(path: Path, suffix: str = "") -> int:
    count = 0
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            continue
        if target.startswith(str(path)) and target.endswith(suffix):
            count += 1
    return count


def _build_tiny_moe(native: Path) -> None:
    torch.manual_seed(1234)
    Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            num_hidden_layers=2,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=128,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            num_experts=64,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
        )
    ).save_pretrained(native)


@pytest.mark.parametrize("method", ["gptq", "rtn"])
def test_offload_keeps_open_file_backed_mappings_bounded(tmp_path, method, monkeypatch):
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("needs /proc/self/fd")
    if resource is None or not hasattr(resource, "RLIMIT_NOFILE"):
        pytest.skip("needs RLIMIT_NOFILE")
    if not TRACKFD_SUPPORTED:
        pytest.skip("needs mmap trackfd=False; the rlimit fallback test covers older Pythons")
    # The tiny modules are below the normal small-module skip; force the
    # mapping path so the test measures descriptors, not the size heuristic.
    monkeypatch.setattr(offload_utils, "_SMALL_MODULE_OFFLOAD_BYTES", 0)

    # Deterministic low limit: 393 per-projection mappings cannot fit, while
    # an untracked mapping needs no descriptor at all.
    original_soft, original_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if original_hard <= 256:
        pytest.skip("hard RLIMIT_NOFILE is already below the test bound")
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, original_hard))

    native = tmp_path / "native"
    _build_tiny_moe(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)

    offload_dir = tmp_path / "offload"
    common = {
        "bits": 4,
        "group_size": 32,
        "placement": PlacementConfig(device="cpu"),
        "offload": OffloadConfig(enabled=True, path=str(offload_dir)),
        "moe": MoEConfig(routing=ExpertsRoutingOverride()),
    }
    config = (
        RTNConfig(**common)
        if method == "rtn"
        else QuantizeConfig(desc_act=False, **common)
    )
    try:
        model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
        model.quantize(
            CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (original_soft, original_hard))

    # The file-backed views outlive quantize(); one tracked mapping per
    # projection would keep hundreds of descriptors open on this model.
    assert _file_backed_fd_count(offload_dir) <= OFFLOAD_FD_BOUND


def test_checkpoint_load_keeps_open_mappings_bounded(tmp_path):
    """Loading a quantized MoE must not keep one descriptor per module mapping."""

    if not Path("/proc/self/fd").is_dir():
        pytest.skip("needs /proc/self/fd")
    if resource is None or not hasattr(resource, "RLIMIT_NOFILE"):
        pytest.skip("needs RLIMIT_NOFILE")
    if not TRACKFD_SUPPORTED:
        pytest.skip("needs mmap trackfd=False; the rlimit fallback test covers older Pythons")

    native = tmp_path / "native"
    _build_tiny_moe(native)
    tokenizer = _build_local_tokenizer(native)
    calibration = _build_calibration_dataset(tokenizer)
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        moe=MoEConfig(routing=ExpertsRoutingOverride()),
    )
    model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    saved = tmp_path / "quantized"
    model.save(str(saved))
    del model

    # The checkpoint has 384 module groups; a tracked mapping per group cannot
    # fit, while an untracked mapping needs no descriptor at all.
    original_soft, original_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if original_hard <= 256:
        pytest.skip("hard RLIMIT_NOFILE is already below the test bound")
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, original_hard))
    try:
        loaded = GPTQModel.load(str(saved), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (original_soft, original_hard))

    assert sum(parameter.numel() for parameter in loaded.model.parameters()) > 0
    assert _fd_count_under(saved) <= OFFLOAD_FD_BOUND


def test_nofile_limit_fallback_raises_soft_limit(monkeypatch):
    """Without trackfd, the loader takes the whole hard descriptor limit."""

    if resource is None or not hasattr(resource, "RLIMIT_NOFILE"):
        pytest.skip("needs RLIMIT_NOFILE")
    from gptqmodel.utils import fd_limit

    original_soft, original_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if original_hard == resource.RLIM_INFINITY:
        pytest.skip("hard RLIMIT_NOFILE is unlimited")
    low = min(original_soft, 256)
    if original_hard <= low:
        pytest.skip("hard RLIMIT_NOFILE is already at the test limit")
    resource.setrlimit(resource.RLIMIT_NOFILE, (low, original_hard))
    try:
        monkeypatch.setattr(fd_limit, "TRACKFD_SUPPORTED", False)
        fd_limit.ensure_nofile_limit()
        raised_soft, raised_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        assert raised_soft > low
        assert raised_hard == original_hard
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (original_soft, original_hard))
