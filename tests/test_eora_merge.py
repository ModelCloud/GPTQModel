import threading
from itertools import permutations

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


def _segment_processor(segments, target_device=torch.device("cpu")):
    processor = object.__new__(EoraProcessor)
    processor.lock = threading.Lock()
    processor._segment_accumulators = {"layer.proj": segments}
    processor._module_target_devices = {"layer.proj": target_device}
    return processor


@pytest.mark.parametrize(
    "arrival",
    [
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ],
)
def test_eora_finalize_reduces_segments_in_device_order(arrival):
    # CPU payloads keyed by CUDA device identities simulate capture arrival
    # order.  The cancelling off-diagonal exposes non-associative float sums.
    payloads = [
        torch.tensor([[1e20, 1e20], [1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[1e20, -1e20], [-1e20, 1e20]], dtype=torch.float32),
        torch.ones(2, 2, dtype=torch.float32),
    ]
    segments = {
        torch.device(f"cuda:{index}"): {"total": payloads[index], "token_count": 1}
        for index in arrival
    }
    processor = _segment_processor(segments)

    actual = processor._finalize_eigen_scaling_matrix("layer.proj")

    expected = torch.zeros(2, 2, dtype=torch.float32)
    for index in range(3):
        expected.add_(payloads[index])
    expected.div_(3.0)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("arrival", list(permutations(range(3))))
def test_eora_finalize_device_order_with_mixed_token_counts(arrival):
    # Token counts only scale the final average divisor, so the segment
    # reduction must still follow device identity rather than arrival order.
    payloads = [
        torch.tensor([[1e20, 1e20], [1e20, 1e10]], dtype=torch.float32),
        torch.tensor([[1e20, -1e20], [-1e20, 1.0]], dtype=torch.float32),
        torch.tensor([[1.0, 2.0], [2.0, 3.0]], dtype=torch.float32),
    ]
    counts = [2, 3, 5]
    naive = torch.zeros(2, 2, dtype=torch.float32)
    for index in (2, 0, 1):
        naive.add_(payloads[index])
    assert naive[0, 1].item() == 0.0

    segments = {
        torch.device(f"cuda:{index}"): {"total": payloads[index], "token_count": counts[index]}
        for index in arrival
    }
    processor = _segment_processor(segments)

    actual = processor._finalize_eigen_scaling_matrix("layer.proj")

    expected = torch.zeros(2, 2, dtype=torch.float32)
    for index in range(3):
        expected.add_(payloads[index])
    expected.div_(sum(counts))
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert "layer.proj" not in processor._segment_accumulators
    with pytest.raises(RuntimeError, match="were not collected"):
        processor._finalize_eigen_scaling_matrix("layer.proj")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "explicit_target,expected_device",
    [
        (None, torch.device("cpu")),
        (torch.device("cuda:0"), torch.device("cuda:0")),
    ],
)
def test_eora_finalize_implicit_vs_explicit_target_device(explicit_target, expected_device):
    segments = {
        torch.device("cuda:0"): {
            "total": torch.full((2, 2), 2.0, dtype=torch.float32, device="cuda:0"),
            "token_count": 2,
        },
        torch.device("cpu"): {
            "total": torch.full((2, 2), 4.0, dtype=torch.float32),
            "token_count": 4,
        },
    }
    processor = _segment_processor(segments, target_device=explicit_target)

    actual = processor._finalize_eigen_scaling_matrix("layer.proj")

    assert actual.device == expected_device
    assert torch.equal(actual.cpu(), torch.ones(2, 2, dtype=torch.float32))
