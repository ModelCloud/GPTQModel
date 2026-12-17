# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
import threading

import pytest
import torch
import torch.nn as nn

from gptqmodel.utils.hf import suspend_hf_weight_init


def _init_state():
    return (
        torch.nn.init.kaiming_uniform_,
        torch.nn.init.uniform_,
        torch.nn.init.normal_,
    )


def test_suspend_hf_weight_init_does_not_patch_torch_globals():
    original_state = _init_state()
    with suspend_hf_weight_init():
        assert _init_state() == original_state
        linear = nn.Linear(32, 32, bias=False)
        assert torch.isfinite(linear.weight).all()
        assert torch.count_nonzero(linear.weight) > 0
    assert _init_state() == original_state


def test_suspend_hf_weight_init_does_not_patch_transformers_init_weights():
    pytest.importorskip("transformers")
    from transformers.modeling_utils import PreTrainedModel

    original = PreTrainedModel.init_weights
    with suspend_hf_weight_init():
        assert PreTrainedModel.init_weights is original
    assert PreTrainedModel.init_weights is original


def test_suspend_hf_weight_init_is_nested_and_exception_safe():
    original_state = _init_state()
    with pytest.raises(RuntimeError, match="boom"):
        with suspend_hf_weight_init():
            with suspend_hf_weight_init():
                assert _init_state() == original_state
                raise RuntimeError("boom")
    assert _init_state() == original_state


def test_suspend_hf_weight_init_is_reentrant_across_threads():
    original_state = _init_state()
    barrier = threading.Barrier(4)
    errors = []

    def worker():
        try:
            with suspend_hf_weight_init():
                barrier.wait(timeout=10)
                assert _init_state() == original_state
                with suspend_hf_weight_init():
                    assert _init_state() == original_state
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
