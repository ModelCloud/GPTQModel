# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
import threading

import pytest
import torch
import torch.nn as nn


def _init_state():
    return (
        torch.nn.init.kaiming_uniform_,
        torch.nn.init.uniform_,
        torch.nn.init.normal_,
    )


def test_init_suspension_compatibility_scope_is_removed():
    import gptqmodel.utils.hf as hf_module

    assert "suspend_hf_weight_init" not in vars(hf_module)
    assert "suspend_hf_weight_init" not in hf_module.__all__


def test_model_construction_leaves_torch_init_globals_untouched():
    original_state = _init_state()
    linear = nn.Linear(32, 32, bias=False)
    assert torch.isfinite(linear.weight).all()
    assert torch.count_nonzero(linear.weight) > 0
    assert _init_state() == original_state


def test_model_construction_leaves_transformers_init_weights_untouched():
    pytest.importorskip("transformers")
    from transformers.modeling_utils import PreTrainedModel

    original = PreTrainedModel.init_weights
    nn.Linear(16, 16)
    assert PreTrainedModel.init_weights is original


def test_concurrent_model_construction_leaves_torch_init_globals_untouched():
    original_state = _init_state()
    barrier = threading.Barrier(4)
    errors = []

    def worker():
        try:
            barrier.wait(timeout=10)
            linear = nn.Linear(32, 32, bias=False)
            assert torch.isfinite(linear.weight).all()
            assert torch.count_nonzero(linear.weight) > 0
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert _init_state() == original_state
