# SPDX-License-Identifier: Apache-2.0
"""Native Gemma3 replay only transfers metadata for the active layer type."""

from collections import Counter
from threading import Lock, local

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper import forward_executor
from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3TextConfig
from gptqmodel.models.ports.native.gemma3.modeling_gemma3 import Gemma3ForCausalLM
from gptqmodel.utils import looper_helpers
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


def _tensor_leaves(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for part in value.values():
            yield from _tensor_leaves(part)
    elif isinstance(value, (tuple, list)):
        for part in value:
            yield from _tensor_leaves(part)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native CUDA transfers")
@pytest.mark.parametrize(
    "parallel",
    (
        pytest.param(False, id="serial"),
        pytest.param(
            True,
            id="parallel",
            marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices"),
        ),
    ),
)
def test_unused_native_layer_type_metadata_does_not_cross_devices(tmp_path, monkeypatch, parallel):
    config = Gemma3TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        max_position_embeddings=128, sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    Gemma3ForCausalLM(config).eval().save(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=128)
    cfg = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=False),
                         auto_forward_data_parallel=parallel)
    generator = torch.Generator().manual_seed(1234)
    rows = [
        {"input_ids": torch.randint(3, 128, (64,), generator=generator),
         "attention_mask": torch.tensor([0] * 3 + [1] * 61)}
        for _ in range(6)
    ]
    counts = {False: Counter(), True: Counter()}
    active_layer = local()
    lock = Lock()
    devices_seen = {False: set(), True: set()}
    eager = True
    serial_run = forward_executor.ForwardExecutor.run_single
    parallel_run = forward_executor.ForwardExecutor.run_parallel
    transfer = looper_helpers.move_replay_kwarg_to_device

    def observe_layer(layer, run, *args, **kwargs):
        active_layer.layer_type = model._resolve_layer_replay_type(layer, config.layer_types)
        try:
            return run(*args, **kwargs)
        finally:
            active_layer.layer_type = None

    def observe_serial(executor, **kwargs):
        return observe_layer(kwargs["module"], serial_run, executor, **kwargs)

    def observe_worker(module, *args, **kwargs):
        return observe_layer(module, looper_helpers.forward_batch_worker, module, *args, **kwargs)

    def observe_parallel(executor, **kwargs):
        return parallel_run(executor, forward_batch_worker_fn=observe_worker, **kwargs)

    def observe_transfer(key, value, device):
        moved = (
            looper_helpers.move_nested_to_device(value, device=device)
            if eager else transfer(key, value, device)
        )
        current_type = getattr(active_layer, "layer_type", None)
        if isinstance(value, dict) and "by_type" in value and current_type:
            batch_counts = Counter()
            for layer_type, source in value["by_type"].items():
                target = moved["by_type"][layer_type]
                for before, after in zip(_tensor_leaves(source), _tensor_leaves(target), strict=True):
                    if before.device != after.device:
                        batch_counts["used" if layer_type == current_type else "unused"] += before.nbytes
            with lock:
                counts[eager].update(batch_counts)
                devices_seen[eager].add(device)
        return moved

    monkeypatch.setattr(forward_executor.ForwardExecutor, "run_single", observe_serial)
    monkeypatch.setattr(forward_executor.ForwardExecutor, "run_parallel", observe_parallel)
    monkeypatch.setattr(forward_executor, "move_replay_kwarg_to_device", observe_transfer)
    monkeypatch.setattr(looper_helpers, "move_replay_kwarg_to_device", observe_transfer)
    packed = {}
    for eager in (True, False):
        model = GPTQModel.load(str(tmp_path), quantization=cfg, backend=BACKEND.TORCH)
        model.quantize(CalibrationConfig(device="cpu", dataset=rows, batch_size=2, min_length=1), backend=BACKEND.TORCH)
        assert model.quantized
        packed[eager] = {
            key: tensor.detach().cpu()
            for key, tensor in model.model.state_dict().items()
            if key.rsplit(".", 1)[-1] in {"qweight", "qzeros", "scales", "g_idx"}
        }

    if parallel:
        assert devices_seen[True] == devices_seen[False]
        assert len(devices_seen[True]) >= 2
    assert counts[True]["unused"] > 0
    assert counts[False]["unused"] == 0
    assert len(packed[True]) == 56
    assert packed[True].keys() == packed[False].keys()
    for key, expected in packed[True].items():
        assert torch.equal(packed[False][key], expected), key
