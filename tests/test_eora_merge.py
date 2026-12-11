import threading

import pytest
import torch

from gptqmodel.eora.eora import eora_process_input
from gptqmodel.looper.eora_processor import EoraProcessor


def _processor_for_uniformity():
    processor = object.__new__(EoraProcessor)
    processor.lock = threading.Lock()
    processor._segment_accumulators = {"layer.proj": {}}
    processor._module_target_devices = {"layer.proj": torch.device("cpu")}
    processor.num_batches = 16
    processor._batch_tls = threading.local()
    processor.eora_process_input = eora_process_input
    return processor


class _FakeModule(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(0, device=device))


def test_eora_covariance_weights_every_batch_uniformly():
    torch.manual_seed(0)
    cols = 8
    batches = [
        torch.randn(1, 3, cols, dtype=torch.float32)
        for _ in range(16)
    ]
    processor = _processor_for_uniformity()
    hook = processor.pre_process_fwd_hook("layer.proj")
    module = _FakeModule(torch.device("cpu"))

    for batch_index, sample in enumerate(batches):
        processor._set_current_batch_index(batch_index)
        hook(module, (sample,), None)

    actual = processor._finalize_eigen_scaling_matrix("layer.proj")
    tokens = torch.cat(batches, dim=1).reshape(-1, cols).double()
    oracle = tokens.T @ tokens / tokens.shape[0]

    torch.testing.assert_close(actual.double(), oracle, rtol=1e-6, atol=1e-6)


def test_eora_process_input_forms_covariance_with_one_flattened_matmul(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(4, 5, 16, dtype=torch.float32)
    calls = []
    real_matmul = torch.matmul

    def recording_matmul(left, right):
        calls.append((tuple(left.shape), tuple(right.shape)))
        return real_matmul(left, right)

    monkeypatch.setattr(torch, "matmul", recording_matmul)

    batch, covariance, token_count = eora_process_input((x,), "layer.proj", 16, torch.device("cpu"))

    assert batch == 4
    assert token_count == 20
    # One [H, B*S] @ [B*S, H] GEMM, not a per-batch-element [B, H, H] stack.
    assert calls == [((16, 20), (20, 16))]
    flat = x.reshape(-1, 16)
    torch.testing.assert_close(covariance, flat.T @ flat, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_eora_process_input_preserves_device():
    device = torch.device("cuda", 0)
    sample = torch.randn(1, 4, 6, device=device, dtype=torch.float16)

    batch, contribution, sample_count = eora_process_input(
        input=(sample,),
        name="test",
        sample_size=32,
        device=device,
    )

    assert batch == 1
    assert sample_count == 4
    assert contribution.device == device
    assert contribution.dtype == torch.float32
