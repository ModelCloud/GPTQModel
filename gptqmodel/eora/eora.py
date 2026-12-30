# SPDX-FileCopyrightText: 2024-2025 NVIDIA CORPORATION
# SPDX-FileCopyrightText: 2025 ModelCloud.ai (qubitium@modelcloud.ai)
# SPDX-License-Identifier: Apache-2.0
# EoRA arXiv https://arxiv.org/abs/2410.21271
# EoRA Official Repo: https://github.com/NVlabs/EoRA
# This file has been modified by ModelCloud.AI team and qubitium@modelcloud.ai for adoption into GPT-QModel

# EoRA
# @article{liu2024eora,
#   title={EoRA: Training-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation},
#   author={Liu, Shih-Yang and Yang, Huck and Wang, Chien-Yi and Fung, Nai Chit and Yin, Hongxu and Sakr, Charbel and Muralidharan, Saurav and Cheng, Kwang-Ting and Kautz, Jan and Wang, Yu-Chiang Frank and others},
#   journal={arXiv preprint arXiv:2410.21271},
#   year={2024}
# }

import torch
from torch import Tensor

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..utils.logger import setup_logger
from ..utils.metal_linalg import svd as _metal_svd
from ..utils.rocm import IS_ROCM
from ..utils.torch import TORCH_GTE_210


log = setup_logger()


def eora_process_input(
    input: Tensor,
    name: str,
    sample_size: int,
    device: torch.device,
) -> tuple[int, torch.Tensor, int]:
    """Prepare an unnormalized covariance contribution for EoRA.

    The contribution remains on the originating device so multi-GPU execution
    can accumulate locally before one final normalization.
    """

    inp = input[0].to(device=device, dtype=torch.float32)
    if inp.dim() == 2:
        inp = inp.unsqueeze(0)

    batch = inp.shape[0]
    token_count = inp.shape[0] * inp.shape[1]
    # Flatten batch and sequence before the GEMM. Reducing the per-element
    # [B, H, H] stack would materialize B hidden x hidden temporaries; one
    # flattened GEMM produces only the H x H covariance.
    flat = inp.reshape(-1, inp.shape[-1])
    contribution = torch.matmul(flat.transpose(0, 1), flat).detach().to(dtype=torch.float32)

    del inp, flat

    return batch, contribution, token_count


def eora_compute_lora(
    w_wq_delta: Tensor,  # need the w (original weight) and wq (quantized qweight) delta in float32
    name: str,
    eigen_scaling_diag_matrix: torch.Tensor,
    rank: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Compute EoRA low-rank A/B from the original/quantized weight residual.

    When expanding the calibration data size for EoRA, I suggest maintaining
    the balance by allocating 50% to general input (C4) and the remaining 50%
    to downstream task data.
    """

    assert w_wq_delta.dtype == torch.float32

    # The eigensolve runs in float64. MPS has no float64 tensors, so solve on
    # the CPU there and move the float32 scaling matrices back to `device`.
    eigh_device = torch.device("cpu") if torch.device(device).type == "mps" else device
    raw_scaling_diag_matrix = eigen_scaling_diag_matrix.to(device=eigh_device, dtype=torch.float64)

    if IS_ROCM and not TORCH_GTE_210:
        # hip cannot resolve linalg ops
        original_backend = torch.backends.cuda.preferred_linalg_library()
        torch.backends.cuda.preferred_linalg_library(backend="magma")

    L, Q = linalg_dispatch("eigh", raw_scaling_diag_matrix)
    # The eigensolve owns only `L` and `Q`; release its float64 input before
    # the scaling matrices are materialized.
    del raw_scaling_diag_matrix

    if not torch.isfinite(L).all():
        raise FloatingPointError(f"EoRA covariance eigensolve produced non-finite eigenvalues for `{name}`.")

    # Eigenvalues below the numerical-rank cutoff cannot be inverted reliably.
    # Tiny or slightly negative values from float32 covariance accumulation
    # become arbitrarily large outliers in 1/sqrt(lambda) and propagate into
    # the low-rank adapter, so clamp the spectrum by truncating them to zero.
    relative_tolerance = min(1.0, max(1, L.numel()) * torch.finfo(torch.float32).eps)
    maximum = L[-1].clamp_min(0.0)
    cutoff = maximum * relative_tolerance
    retained = L > cutoff

    discarded_count = int((~retained).sum().item())
    if discarded_count:
        negative_count = int((L < 0).sum().item())
        log.warning(
            f"EoRA: covariance for `{name}` is numerically rank deficient; using a truncated pseudoinverse "
            f"and discarding {discarded_count}/{L.numel()} eigenvalues at or below {cutoff.item():.3e} "
            f"(negative={negative_count}, min={L[0].item():.3e}, max={L[-1].item():.3e}, "
            f"rtol={relative_tolerance:.3e})."
        )

    sqrtEigenvalues = torch.zeros_like(L)
    sqrtEigenvalues[retained] = torch.sqrt(L[retained])

    invSqrtEigenvalues = torch.zeros_like(L)
    invSqrtEigenvalues[retained] = torch.rsqrt(L[retained])

    # `eigh` returns ascending eigenvalues, so the discarded (zeroed) columns
    # are at the front of `scaling_diag_matrix`. NVPL LAPACK, which PyTorch
    # links on aarch64 (GB10), aborts inside `sgesdd` when a float32 input has
    # leading all-zero columns: "SLASCL parameter number 4 had an illegal
    # value" followed by SIGBUS/heap corruption. Move the retained eigenspace
    # first; a column permutation leaves the singular values and the adapter
    # unchanged because `scaling_matrix_inv`'s discarded rows are zero.
    # On Qwen2.5-0.5B this stays within float32 SVD noise of the old layout
    # (same-input max diff 1.4e-5; wikitext2 PPL 21.8076 vs 21.8062), and
    # slicing the zeroed columns is not closer to the float64 reference.
    retained_idx = torch.nonzero(retained, as_tuple=False).flatten()
    discarded_idx = torch.nonzero(~retained, as_tuple=False).flatten()
    column_order = torch.cat((retained_idx, discarded_idx)).to(device=Q.device)

    del L, retained, retained_idx, discarded_idx

    # Materialize the two float32 scaling matrices directly in bounded column
    # chunks. The previous code first built both matrices as full float64
    # temporaries, cast each one while the float64 copy was still live, and
    # then copied the entire diagonal matrix again to permute its columns.
    # Each chunk computes the same float64 product and float32 cast as before,
    # so the values are bit-identical without holding the full float64 planes.
    height = Q.shape[0]
    scaling_diag_matrix = torch.empty((height, height), dtype=torch.float32, device=device)
    scaling_matrix_inv = torch.empty((height, height), dtype=torch.float32, device=device)
    chunk_cols = max(
        1,
        min(
            max(1, height // 4),
            (1024 * 1024) // max(1, height * 8),
        ),
    )
    for start in range(0, height, chunk_cols):
        stop = min(height, start + chunk_cols)
        columns = column_order[start:stop]
        q_chunk = Q[:, columns]
        scaling_matrix_inv[start:stop, :] = (invSqrtEigenvalues[columns].unsqueeze(1) * q_chunk.T).to(
            device=device, dtype=torch.float32
        )
        q_chunk.mul_(sqrtEigenvalues[columns].unsqueeze(0))
        scaling_diag_matrix[:, start:stop] = q_chunk.to(device=device, dtype=torch.float32)
        del q_chunk

    del Q, sqrtEigenvalues, invSqrtEigenvalues, column_order

    delta_scale = torch.matmul(w_wq_delta, scaling_diag_matrix)
    del scaling_diag_matrix

    U, S, V = _metal_svd(delta_scale, full_matrices=False)
    del delta_scale
    lowrank_r = rank
    truc_s = S[:lowrank_r]
    truc_u = U[:, :lowrank_r]
    truc_v = torch.matmul(V[:lowrank_r, :], scaling_matrix_inv)
    del U, S, V, scaling_matrix_inv
    truc_sigma = torch.diag(truc_s)

    sqrtS = torch.sqrt(truc_sigma)
    B = torch.matmul(truc_u, sqrtS).to(dtype=dtype)  # default to float16, check if we should save to float32
    A = torch.matmul(sqrtS, truc_v).to(dtype=dtype)  # default to float16, check if we should save to float32

    del w_wq_delta, truc_s, truc_u, truc_v, truc_sigma, sqrtS

    # revert linalg backend
    if IS_ROCM and not TORCH_GTE_210:
        torch.backends.cuda.preferred_linalg_library(original_backend)

    return A, B
