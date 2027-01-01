# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""VPTQ (vector post-training quantization) coverage.

Three parts of the VPTQ path can silently corrupt weights, so each one is
pinned against an independent oracle:

1. the bit-level index packer, which must stay byte-identical to the upstream
   `microsoft/VPTQ` layout (`(residual << index_bits) | index` in a
   little-endian 32-bit word stream) so checkpoints stay interoperable
2. the quantizer -> module reconstruction round trip, including permutation,
   per-channel normalization and residual refinement
3. the Torch and CUDA inference implementations, checked for activation-dtype
   preservation and accuracy against independent Torch oracles

The oracles below are written independently of the production code: the packer
oracle is a pure-Python bit writer and the reconstruction oracle walks the
codebooks with explicit element indexing.
"""

import copy
import gc
import math
import sys
import threading
from pathlib import Path

import pytest
import torch
import transformers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import PreTrainedTokenizerFast
from transformers.models.gpt2.modeling_gpt2 import GPT2Config, GPT2LMHeadModel
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.adapter.adapter import Lora
from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.nn_modules.qlinear import vptq_torch as vptq_torch_module
from gptqmodel.nn_modules.qlinear.vptq_cuda import (
    VPTQCudaLinear,
    _vptq_cuda_fused_max_rows,
)
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.quantization import vptq as vptq_module
from gptqmodel.quantization.config import FORMAT, METHOD, Fallback, QuantizeConfig, VPTQConfig
from gptqmodel.quantization.vptq import (
    VPTQ,
    VPTQQuantResult,
    _chunked_assign,
    _matrix_to_vectors,
    _weighted_kmeans,
)
from gptqmodel.utils.vptq import (
    pack_vptq_indices,
    unpack_vptq_indices,
    vptq_group_for_column,
    vptq_group_setting,
    vptq_index_bits,
    vptq_outlier_enabled,
    vptq_packed_words,
)


# ---------------------------------------------------------------------------
# independent oracles
# ---------------------------------------------------------------------------
def oracle_pack(indices, index_bits, res_indices=None, res_bits=0):
    """Pure-Python reference packer for the upstream little-endian bitstream."""

    rows = len(indices)
    columns = len(indices[0])
    total_bits = index_bits + res_bits
    words = (columns * total_bits + 31) // 32
    packed = [[0] * words for _ in range(rows)]
    for row in range(rows):
        for column in range(columns):
            value = int(indices[row][column])
            if res_indices is not None:
                value |= int(res_indices[row][column]) << index_bits
            for bit in range(total_bits):
                if (value >> bit) & 1:
                    position = column * total_bits + bit
                    packed[row][position // 32] |= 1 << (position % 32)
    return packed


def oracle_unpack(words, index_bits, num_elements, res_bits=0):
    """Pure-Python inverse of :func:`oracle_pack`."""

    total_bits = index_bits + res_bits
    indices = []
    res_indices = []
    for element in range(num_elements):
        value = 0
        for bit in range(total_bits):
            position = element * total_bits + bit
            if (int(words[position // 32]) >> (position % 32)) & 1:
                value |= 1 << bit
        indices.append(value & ((1 << index_bits) - 1))
        if res_bits:
            res_indices.append((value >> index_bits) & ((1 << res_bits) - 1))
    return indices, (res_indices if res_bits else None)


def oracle_reconstruct(result, module):
    """Rebuild the dense weight from a quantizer result with explicit indexing."""

    dtype = torch.float32
    vector_len = module.vector_len
    rows = module.num_indices * vector_len
    device = module.centroids.weight.device

    def lookup(codebook, index_rows):
        table = codebook.to(device=device, dtype=dtype).reshape(-1, vector_len)
        dense = torch.zeros((rows, len(index_rows[0])), dtype=dtype, device=device)
        for row, index_row in enumerate(index_rows):
            for column, index in enumerate(index_row):
                dense[row * vector_len:(row + 1) * vector_len, column] = table[int(index)]
        return dense

    main = torch.cat(
        [
            lookup(result.centroids[group], result.indices[group])
            for group in range(1, module.group_num + 1)
        ],
        dim=1,
    )
    if module.enable_residual:
        main = main + torch.cat(
            [
                lookup(result.res_centroids[group], result.res_indices[group])
                for group in range(1, module.group_num + 1)
            ],
            dim=1,
        )

    if module.row_padding > 0:
        main = main[: -module.row_padding]

    if module.enable_outlier:
        outlier_table = result.centroids[0].to(device=device, dtype=dtype).reshape(
            -1, module.outlier_vector_len
        )
        outlier = torch.zeros(
            (module.outlier_num_indices * module.outlier_vector_len, module.outlier_size),
            dtype=dtype,
            device=device,
        )
        for row, index_row in enumerate(result.indices[0]):
            for column, index in enumerate(index_row):
                outlier[
                    row * module.outlier_vector_len:(row + 1) * module.outlier_vector_len, column
                ] = outlier_table[int(index)]
        if module.outlier_row_padding > 0:
            outlier = outlier[: -module.outlier_row_padding]
        main = torch.cat([outlier, main], dim=1)

    # the last group is zero-padded up to `group_size`; those columns are not
    # part of the weight matrix
    if main.shape[1] > module.in_features:
        main = main[:, : module.in_features]

    if module.enable_perm:
        main = main[:, torch.argsort(result.perm.to(device=device, dtype=torch.int64))]

    if module.enable_norm:
        scale = result.weight_scale.to(device=device, dtype=module.codebook_dtype).float()
        bias = result.weight_bias.to(device=device, dtype=module.codebook_dtype).float()
        if module.norm_dim == 0:
            main = main * scale + bias
        else:
            main = main * scale.unsqueeze(1) + bias.unsqueeze(1)

    return main.to(module.codebook_dtype).float()


_ORACLE_EPS = 1e-12


def oracle_group_setting(
    in_features,
    *,
    npercent,
    group_size,
    group_num,
    enable_outlier,
):
    """Resolve the VPTQ group layout without calling the production helper."""

    initial_outlier_size = int(math.ceil((npercent / 100.0) * in_features))
    initial_outlier_size = max(0, min(in_features, initial_outlier_size))
    if not enable_outlier:
        initial_outlier_size = 0
    remaining_columns = in_features - initial_outlier_size

    if group_num != -1:
        if enable_outlier:
            pad = remaining_columns % group_num
            outlier_size = initial_outlier_size + pad
            resolved_group_size = (in_features - outlier_size) // group_num
        else:
            outlier_size = 0
            resolved_group_size = int(math.ceil(remaining_columns / group_num))
        resolved_group_num = group_num
    elif group_size != -1:
        outlier_size = initial_outlier_size
        resolved_group_num = int(math.ceil((in_features - outlier_size) / group_size))
        resolved_group_size = group_size
    else:
        outlier_size = initial_outlier_size
        resolved_group_num = 1
        resolved_group_size = in_features - outlier_size

    return outlier_size, resolved_group_size, resolved_group_num


def oracle_matrix_to_vectors(data, vector_len):
    """Split a matrix into vectors along rows using only test-local arithmetic."""

    rows, columns = data.shape
    pad = (-rows) % vector_len
    if pad:
        data = torch.cat(
            [data, torch.zeros((pad, columns), dtype=data.dtype, device=data.device)],
            dim=0,
        )
    vectors = data.permute(1, 0).reshape(columns, -1, vector_len).reshape(-1, vector_len)
    return vectors, rows + pad


def oracle_vectors_to_matrix(vectors, columns, padded_rows, rows):
    """Inverse of :func:`oracle_matrix_to_vectors`."""

    data = vectors.reshape(columns, padded_rows // vectors.shape[-1], vectors.shape[-1])
    return data.permute(1, 0, 2).reshape(padded_rows, columns)[:rows]


def oracle_assign(data, centroids):
    """Return nearest-centroid assignments and true squared distances."""

    centroids_norm = (centroids * centroids).sum(dim=1)
    distance = centroids_norm.unsqueeze(0) - 2.0 * (data @ centroids.t())
    best_distance, best_index = distance.min(dim=1)
    return best_index, best_distance + (data * data).sum(dim=1)


def oracle_assign_with_gap(data, centroids):
    """Return nearest-centroid assignments plus the best/second-best gap.

    The gap lets the parity test distinguish a real assignment bug from two
    centroids that are numerically tied under the expanded squared-distance
    form used by both the production quantizer and this oracle.
    """

    centroids_norm = (centroids * centroids).sum(dim=1)
    distance = centroids_norm.unsqueeze(0) - 2.0 * (data @ centroids.t())
    best_distance, best_index = distance.min(dim=1)
    if distance.shape[1] < 2:
        gap = torch.full_like(best_distance, float("inf"))
    else:
        top2 = distance.topk(2, dim=1, largest=False).values
        gap = top2[:, 1] - top2[:, 0]
    return best_index, best_distance + (data * data).sum(dim=1), gap


def oracle_weighted_kmeans(data, num_centroids, weights, *, iters, tol, seed):
    """Independent Lloyd implementation with the production initialization order."""

    num_rows = data.shape[0]
    generator = torch.Generator(device=data.device)
    generator.manual_seed(int(seed))
    permutation = torch.randperm(num_rows, generator=generator, device=data.device)
    if num_centroids <= num_rows:
        init_index = permutation[:num_centroids]
    else:
        repeats = (num_centroids + num_rows - 1) // num_rows
        init_index = permutation.repeat(repeats)[:num_centroids]
    centroids = data[init_index].clone()

    if weights is None:
        weights = torch.ones(num_rows, dtype=data.dtype, device=data.device)
    else:
        weights = weights.to(dtype=data.dtype, device=data.device)

    previous_inertia = None
    for _ in range(max(1, int(iters))):
        assignment, residual = oracle_assign(data, centroids)
        inertia = (residual.double() * weights.double()).sum().item()

        weighted = data * weights.unsqueeze(1)
        sums = torch.zeros_like(centroids).index_add_(0, assignment, weighted)
        counts = torch.zeros(
            num_centroids, dtype=data.dtype, device=data.device
        ).index_add_(0, assignment, weights)
        # Independent reference for the weighted mean: divide by the bucket's
        # real total weight, never an epsilon floor, and keep `inf`/`nan` out
        # of the empty buckets, which retain their previous centroid.
        empty = counts <= 0
        divisor = torch.where(empty, torch.ones_like(counts), counts)
        updated = sums / divisor.unsqueeze(1)
        if bool(empty.any()):
            updated[empty] = centroids[empty]
        centroids = updated

        if previous_inertia is not None:
            denominator = max(abs(previous_inertia), _ORACLE_EPS)
            if abs(previous_inertia - inertia) <= tol * denominator:
                break
        previous_inertia = inertia

    return centroids


def oracle_inverse_hessian_cholesky(hessian, percdamp):
    """Independent `(H + damp * mean(diag(H)) I)^-1 = U^T U` reference."""

    damped = hessian.clone()
    diagonal = torch.arange(damped.shape[0], device=damped.device)
    damped[diagonal, diagonal] += float(percdamp) * float(torch.diagonal(hessian).mean())
    cholesky = torch.linalg.cholesky(damped)
    inverse = torch.cholesky_inverse(cholesky)
    return torch.linalg.cholesky(inverse, upper=True)


def oracle_vptq_pass(
    weight,
    hessian,
    group_bounds,
    vector_lens,
    centroids,
    res_centroids,
    enable_residual,
    outlier_size,
    group_size,
    block_size,
    percdamp,
):
    """Independent sequential VPTQ pass with GPTQ-style error propagation."""

    rows, columns = weight.shape
    device = weight.device
    index_tensors = {}
    res_index_tensors = {}
    index_gaps = {}
    res_index_gaps = {}
    for cidx, (start, end) in enumerate(group_bounds):
        codebook = centroids.get(cidx)
        if codebook is None or end <= start:
            index_tensors[cidx] = None
            res_index_tensors[cidx] = None
            index_gaps[cidx] = None
            res_index_gaps[cidx] = None
            continue
        vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
        num_indices = math.ceil(rows / vector_len)
        index_tensors[cidx] = torch.zeros(
            (num_indices, end - start), dtype=torch.int64, device=device
        )
        index_gaps[cidx] = torch.full(
            (num_indices, end - start), float("inf"), dtype=torch.float32, device=device
        )
        res_codebook = None if res_centroids is None else res_centroids.get(cidx)
        if enable_residual and res_codebook is not None:
            res_index_tensors[cidx] = torch.zeros_like(index_tensors[cidx])
            res_index_gaps[cidx] = torch.full_like(index_gaps[cidx], float("inf"))
        else:
            res_index_tensors[cidx] = None
            res_index_gaps[cidx] = None

    inv_hessian = oracle_inverse_hessian_cholesky(hessian, percdamp).to(torch.float32)
    inv_scale = 1.0 / torch.diagonal(inv_hessian)

    weight = weight.clone().float()
    quantized = torch.zeros_like(weight)
    qerror = torch.zeros_like(weight)

    for block_start in range(0, columns, block_size):
        block_end = min(block_start + block_size, columns)
        block_weight = weight[:, block_start:block_end].clone()
        block_qweight = torch.zeros_like(block_weight)
        block_error = torch.zeros_like(block_weight)
        block_inv = inv_hessian[block_start:block_end, block_start:block_end]

        for k in range(block_end - block_start):
            column_index = block_start + k
            column = block_weight[:, k : k + 1]
            cidx = (
                0
                if column_index < outlier_size
                else 1 + (column_index - outlier_size) // group_size
            )
            codebook = centroids.get(cidx)

            if codebook is None:
                q_column = column.clone()
                assignment = None
                res_assignment = None
            else:
                codebook = codebook.to(dtype=column.dtype)
                vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
                vectors, padded_rows = oracle_matrix_to_vectors(column, vector_len)
                assignment, _, assignment_gap = oracle_assign_with_gap(vectors, codebook)
                selected = codebook[assignment]

                res_assignment = None
                res_codebook = (
                    None if res_centroids is None else res_centroids.get(cidx)
                )
                if res_codebook is not None:
                    res_codebook = res_codebook.to(dtype=column.dtype)
                    res_assignment, _, res_assignment_gap = oracle_assign_with_gap(
                        vectors - selected, res_codebook
                    )
                    selected = selected + res_codebook[res_assignment]

                q_column = oracle_vectors_to_matrix(selected, 1, padded_rows, rows)

            block_qweight[:, k : k + 1] = q_column
            if assignment is not None and index_tensors.get(cidx) is not None:
                group_start = group_bounds[cidx][0]
                index_tensors[cidx][:, column_index - group_start] = assignment
                index_gaps[cidx][:, column_index - group_start] = assignment_gap
            if res_assignment is not None and res_index_tensors.get(cidx) is not None:
                group_start = group_bounds[cidx][0]
                res_index_tensors[cidx][:, column_index - group_start] = res_assignment
                res_index_gaps[cidx][:, column_index - group_start] = res_assignment_gap

            error = (column - q_column) * inv_scale[column_index]
            if k + 1 < block_end - block_start:
                block_weight[:, k + 1 :] -= error @ block_inv[k : k + 1, k + 1 :]
            block_error[:, k : k + 1] = error

        quantized[:, block_start:block_end] = block_qweight
        qerror[:, block_start:block_end] = block_weight - block_qweight
        if block_end < columns:
            weight[:, block_end:] -= (
                block_error @ inv_hessian[block_start:block_end, block_end:]
            )

    return quantized, qerror, index_tensors, res_index_tensors, index_gaps, res_index_gaps


def oracle_vptq_quantize(weight, hessian, qcfg, target_dtype=torch.float32):
    """Complete independent VPTQ reference used to audit the production quantizer."""

    vector_lens = [int(item) for item in qcfg.vector_lens]
    num_centroids = [int(item) for item in qcfg.num_centroids]
    num_res_centroids = [int(item) for item in qcfg.num_res_centroids]
    enable_outlier = (
        vector_lens[0] > 0
        and num_centroids[0] > 1
        and qcfg.npercent > 0
    )
    outlier_size, group_size, group_num = oracle_group_setting(
        weight.shape[1],
        npercent=qcfg.npercent,
        group_size=qcfg.group_size,
        group_num=qcfg.group_num,
        enable_outlier=enable_outlier,
    )

    weight = weight.clone()
    hessian = hessian.to(device=weight.device, dtype=torch.float64).clone()
    dead = torch.diagonal(hessian) == 0
    if bool(dead.any()):
        hessian[dead, dead] = hessian.diag()[~dead].mean()
        weight[:, dead] = 0.0

    mean_diag = torch.diagonal(hessian).mean()
    if float(mean_diag) > 0:
        hessian = hessian / mean_diag

    weight_scale = None
    weight_bias = None
    if qcfg.enable_norm:
        norm_dim = int(qcfg.norm_dim)
        weight_min = weight.amin(dim=norm_dim)
        weight_max = weight.amax(dim=norm_dim)
        scale = (weight_max - weight_min).clamp_min(_ORACLE_EPS)
        weight = (weight - weight_min.unsqueeze(norm_dim)) / scale.unsqueeze(norm_dim)
        weight_scale = scale
        weight_bias = weight_min

    kmeans_weight = None
    if qcfg.kmeans_mode == "hessian":
        kmeans_weight = (
            torch.diagonal(hessian).masked_fill(dead, 0)
            .to(weight.dtype)
            .unsqueeze(0)
            .expand(weight.shape[0], weight.shape[1])
            .contiguous()
        )

    if kmeans_weight is not None and qcfg.enable_norm and int(qcfg.norm_dim) == 0:
        kmeans_weight = (kmeans_weight.double() * weight_scale.double().square()).to(weight.dtype)

    perm = None
    if qcfg.enable_perm:
        perm = torch.argsort(torch.diagonal(hessian), descending=True)
        weight = weight[:, perm]
        hessian = hessian[perm][:, perm]
        if kmeans_weight is not None:
            kmeans_weight = kmeans_weight[:, perm]

    pass_hessian = hessian
    if qcfg.enable_norm and int(qcfg.norm_dim) == 0 and weight_scale is not None:
        channel_scale = weight_scale[perm] if perm is not None else weight_scale
        channel_scale = channel_scale.to(dtype=hessian.dtype, device=hessian.device)
        pass_hessian = hessian * channel_scale.unsqueeze(0) * channel_scale.unsqueeze(1)

    group_bounds = [(0, outlier_size)] + [
        (
            outlier_size + index * group_size,
            min(weight.shape[1], outlier_size + (index + 1) * group_size),
        )
        for index in range(group_num)
    ]

    centroids = {}
    working_centroids = {}
    for cidx, (start, end) in enumerate(group_bounds):
        vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
        num_centroids_for_group = num_centroids[0] if cidx == 0 else num_centroids[1]
        if num_centroids_for_group <= 1 or end <= start:
            centroids[cidx] = None
            working_centroids[cidx] = None
            continue

        vectors, _ = oracle_matrix_to_vectors(weight[:, start:end], vector_len)
        group_weights = None
        if kmeans_weight is not None:
            weight_vectors, _ = oracle_matrix_to_vectors(
                kmeans_weight[:, start:end], vector_len
            )
            group_weights = weight_vectors.mean(dim=1)
        group_centroids = oracle_weighted_kmeans(
            vectors,
            num_centroids_for_group,
            group_weights,
            iters=qcfg.kmeans_iters,
            tol=qcfg.kmeans_tol,
            seed=qcfg.kmeans_seed,
        )
        centroids[cidx] = group_centroids.to(dtype=target_dtype)
        working_centroids[cidx] = centroids[cidx].to(dtype=torch.float32)

    res_centroids = dict.fromkeys(centroids)
    working_res_centroids = dict.fromkeys(centroids)
    enable_residual = num_res_centroids[1] > 1

    quantized, qerror, indices, res_indices, index_gaps, res_index_gaps = oracle_vptq_pass(
        weight=weight,
        hessian=pass_hessian,
        group_bounds=group_bounds,
        vector_lens=vector_lens,
        centroids=working_centroids,
        res_centroids=None,
        enable_residual=False,
        outlier_size=outlier_size,
        group_size=group_size,
        block_size=max(1, int(qcfg.block_size)),
        percdamp=qcfg.percdamp,
    )

    if enable_residual:
        for cidx, (start, end) in enumerate(group_bounds):
            vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
            num_res = num_res_centroids[0] if cidx == 0 else num_res_centroids[1]
            if num_res <= 1 or end <= start:
                continue

            residual_vectors, _ = oracle_matrix_to_vectors(
                qerror[:, start:end], vector_len
            )
            group_weights = None
            if kmeans_weight is not None:
                weight_vectors, _ = oracle_matrix_to_vectors(
                    kmeans_weight[:, start:end], vector_len
                )
                group_weights = weight_vectors.mean(dim=1)
            group_res_centroids = oracle_weighted_kmeans(
                residual_vectors,
                num_res,
                group_weights,
                iters=qcfg.kmeans_iters,
                tol=qcfg.kmeans_tol,
                seed=qcfg.kmeans_seed,
            )
            res_centroids[cidx] = group_res_centroids.to(dtype=target_dtype)
            working_res_centroids[cidx] = res_centroids[cidx].to(dtype=torch.float32)

        quantized, qerror, indices, res_indices, index_gaps, res_index_gaps = oracle_vptq_pass(
            weight=weight,
            hessian=pass_hessian,
            group_bounds=group_bounds,
            vector_lens=vector_lens,
            centroids=working_centroids,
            res_centroids=working_res_centroids,
            enable_residual=True,
            outlier_size=outlier_size,
            group_size=group_size,
            block_size=max(1, int(qcfg.block_size)),
            percdamp=qcfg.percdamp,
        )

    if perm is not None:
        quantized = quantized[:, torch.argsort(perm)]

    if qcfg.enable_norm:
        norm_dim = int(qcfg.norm_dim)
        scale = weight_scale.to(dtype=target_dtype).float()
        bias = weight_bias.to(dtype=target_dtype).float()
        quantized = (
            quantized.float() * scale.unsqueeze(norm_dim)
            + bias.unsqueeze(norm_dim)
        ).to(dtype=torch.float32)

    return {
        "centroids": centroids,
        "indices": indices,
        "index_gaps": index_gaps,
        "res_centroids": res_centroids,
        "res_indices": res_indices,
        "res_index_gaps": res_index_gaps,
        "weight_scale": weight_scale,
        "weight_bias": weight_bias,
        "perm": perm,
        "outlier_size": outlier_size,
        "group_size": group_size,
        "group_num": group_num,
        "quantized_weight": quantized.to(dtype=target_dtype),
    }


def build_quantizer(weight, qcfg, dtype=torch.float32, *, use_fallback=False):
    """Attach a VPTQ quantizer to a real `nn.Linear` holding `weight`."""

    linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=dtype)
    linear.weight.data.copy_(weight.to(dtype))
    quantizer = VPTQ(module=linear, qcfg=qcfg)
    if not use_fallback:
        # Tests that pass a synthetic Hessian exercise that Hessian directly;
        # the calibration-coverage fallback is tested separately.
        quantizer.fallback = None
    return quantizer


def build_module(
    qcfg,
    in_features,
    out_features,
    dtype=torch.float32,
    register_buffers=False,
    bias=False,
    adapter=None,
    linear_cls=VPTQLinear,
):
    """Create a VPTQ inference module matching `qcfg`."""

    return linear_cls(
        bits=qcfg.bits,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        vector_lens=qcfg.vector_lens,
        num_centroids=qcfg.num_centroids,
        num_res_centroids=qcfg.num_res_centroids,
        npercent=qcfg.npercent,
        group_size=qcfg.group_size,
        group_num=qcfg.group_num,
        enable_norm=qcfg.enable_norm,
        norm_dim=qcfg.norm_dim,
        enable_perm=qcfg.enable_perm,
        dtype=dtype,
        register_buffers=register_buffers,
        adapter=adapter,
    )


def test_vptq_backend_mapping_separates_torch_and_cuda_implementations():
    from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
    from gptqmodel.utils.importer import get_kernel_for_backend

    assert get_kernel_for_backend(BACKEND.VPTQ_TORCH, METHOD.VPTQ, FORMAT.VPTQ) is VPTQLinear
    assert get_kernel_for_backend(BACKEND.VPTQ_CUDA, METHOD.VPTQ, FORMAT.VPTQ) is VPTQCudaLinear
    assert VPTQLinear.CONSTRAINTS.backends == (BACKEND.VPTQ_TORCH,)
    assert VPTQCudaLinear.CONSTRAINTS.backends == (BACKEND.VPTQ_CUDA,)


def _vptq_auto_select(device, *, dtype=torch.float16, backend=BACKEND.AUTO):
    from gptqmodel.utils.importer import select_quant_linear

    return select_quant_linear(
        bits=2,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=device,
        backend=backend,
        format=FORMAT.VPTQ,
        quant_method=METHOD.VPTQ,
        dtype=dtype,
        pack_dtype=torch.int32,
    )


def test_vptq_cuda_ranks_above_torch_for_auto_selection():
    """AUTO must rank the native kernel first; ROCm falls back on ``validate_once``.

    Ranking is what decides the tie: both kernels declare ``FORMAT.VPTQ``, and
    the selector's stable sort keeps registry order for equal ranks, which lists
    the portable kernel first. Without a higher rank, every AUTO-loaded VPTQ
    checkpoint decoded on the reference implementation (issue #4591).
    """

    assert VPTQCudaLinear.auto_select_priority(FORMAT.VPTQ) > VPTQLinear.auto_select_priority(FORMAT.VPTQ)

    from gptqmodel.utils.importer import get_auto_backend_kernel_mapping

    order = list(get_auto_backend_kernel_mapping()[METHOD.VPTQ][FORMAT.VPTQ])
    assert order.index(BACKEND.VPTQ_CUDA) < order.index(BACKEND.VPTQ_TORCH)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_vptq_auto_selects_cuda_kernel_on_nvidia(monkeypatch, dtype):
    """On an NVIDIA host with the extension available, AUTO resolves the CUDA kernel."""

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("AUTO resolves the CUDA kernel only on an NVIDIA CUDA host")

    from gptqmodel.utils import importer

    monkeypatch.setattr(importer, "IS_ROCM", False)
    VPTQCudaLinear.cached_validate_once.cache_clear()
    importer.clear_validation_cache()
    try:
        ok, error = VPTQCudaLinear.cached_validate_once()
        if not ok:
            pytest.skip(f"VPTQ_CUDA is unavailable on this host: {error}")
        selected = _vptq_auto_select(torch.device("cuda:0"), dtype=dtype)
    finally:
        VPTQCudaLinear.cached_validate_once.cache_clear()
        importer.clear_validation_cache()

    assert selected is VPTQCudaLinear


def test_vptq_auto_selects_portable_kernel_on_rocm(monkeypatch):
    """A ROCm host must keep the portable kernel even though CUDA outranks it."""

    from gptqmodel.models import _const as model_const
    from gptqmodel.nn_modules.qlinear import vptq_cuda as vptq_cuda_module
    from gptqmodel.utils import importer

    monkeypatch.setattr(model_const, "IS_ROCM", True)
    monkeypatch.setattr(importer, "IS_ROCM", True)
    monkeypatch.setattr(vptq_cuda_module, "IS_ROCM", True)
    VPTQCudaLinear.cached_validate_once.cache_clear()
    importer.clear_validation_cache()
    try:
        selected = _vptq_auto_select(model_const.DEVICE.ROCM, dtype=torch.float16)
    finally:
        VPTQCudaLinear.cached_validate_once.cache_clear()
        importer.clear_validation_cache()

    assert selected is VPTQLinear


def test_vptq_auto_falls_back_when_the_cuda_extension_cannot_build(monkeypatch):
    """A failed JIT probe must select the portable kernel, not fail the load.

    This is what makes the higher AUTO rank safe on an NVIDIA host without a
    CUDA toolchain: the selector has to reject the native kernel up front
    instead of raising on the first forward.
    """

    from gptqmodel.nn_modules.qlinear import vptq_cuda as vptq_cuda_module
    from gptqmodel.utils import importer

    monkeypatch.setattr(vptq_cuda_module, "IS_ROCM", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(vptq_cuda_module, "vptq_cuda_runtime_available", lambda: False)
    monkeypatch.setattr(
        vptq_cuda_module,
        "vptq_cuda_runtime_error",
        lambda: "VPTQ CUDA requires an NVIDIA CUDA device: its torch.ops extension is built from CUDA sources.",
    )
    monkeypatch.setattr(importer, "IS_ROCM", False)
    VPTQCudaLinear.cached_validate_once.cache_clear()
    importer.clear_validation_cache()
    try:
        ok, error = VPTQCudaLinear.cached_validate_once()
        assert ok is False
        assert isinstance(error, ImportError)
        assert "NVIDIA CUDA device" in str(error)
        selected = _vptq_auto_select(torch.device("cuda:0"), dtype=torch.float16)
    finally:
        VPTQCudaLinear.cached_validate_once.cache_clear()
        importer.clear_validation_cache()

    assert selected is VPTQLinear


def test_vptq_cuda_post_init_requires_a_gpu_resident_layer(monkeypatch):
    """The native kernel cannot run ``post_init`` on a CPU-offloaded layer.

    An FP16/BF16 checkpoint whose device map keeps some layers on CPU still
    routes those layers through ``post_init`` on CPU, where the native kernel
    has nothing to execute on. The declaration is what keeps AUTO on the
    portable kernel for that load.
    """

    from gptqmodel.models._const import DEVICE
    from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear as cuda_cls
    from gptqmodel.utils.importer import select_quant_linear

    assert VPTQCudaLinear.CONSTRAINTS.devices == (DEVICE.CUDA,)
    assert (KERNEL_FEATURE.CPU_OFFLOAD in VPTQCudaLinear.SUPPORTS) is False

    monkeypatch.setattr(cuda_cls, "cached_validate_once", classmethod(lambda cls: (True, None)))
    monkeypatch.setattr(cuda_cls, "validate_device", classmethod(lambda cls, _device: None))
    selected = select_quant_linear(
        bits=2,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=torch.device("cuda:0"),
        backend=BACKEND.AUTO,
        format=FORMAT.VPTQ,
        quant_method=METHOD.VPTQ,
        dtype=torch.float16,
        pack_dtype=torch.int32,
        cpu_offload=True,
    )
    assert selected is VPTQLinear


def synthetic_problem(out_features=48, in_features=64, seed=0):
    """Return a small `(weight, hessian)` pair with a well conditioned Hessian."""

    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, generator=generator) * 0.05
    features = torch.randn(256, in_features, generator=generator) @ torch.randn(
        in_features, in_features, generator=generator
    ) * 0.2
    hessian = (features.double().t() @ features.double()) / features.shape[0]
    return weight, hessian


# ---------------------------------------------------------------------------
# index packing
# ---------------------------------------------------------------------------
def test_vptq_index_bits_and_word_counts():
    assert [vptq_index_bits(value) for value in (1, 2, 3, 4, 5, 8, 9, 16, 4096)] == [
        0, 1, 2, 2, 3, 3, 4, 4, 12,
    ]
    # Word counts round up: 32 bits fit one word, one extra bit needs two.
    assert vptq_packed_words(32, 1) == 1
    assert vptq_packed_words(33, 1) == 2
    assert vptq_packed_words(1, 32) == 1
    assert vptq_packed_words(2, 32) == 2
    assert vptq_packed_words(8, 12) == 3
    with pytest.raises(ValueError):
        vptq_index_bits(0)
    with pytest.raises(ValueError):
        vptq_packed_words(1, 0)


@pytest.mark.parametrize(
    ("index_bits", "res_bits"),
    [(1, 0), (2, 0), (4, 0), (8, 0), (12, 0), (12, 4), (6, 4), (16, 0)],
)
@pytest.mark.parametrize("num_elements", [1, 2, 7, 8, 9, 16, 31, 32, 33, 65])
def test_vptq_pack_matches_oracle(index_bits, res_bits, num_elements):
    """Packed words must match the independent bit writer bit-for-bit."""

    generator = torch.Generator().manual_seed(index_bits * 100 + num_elements)
    indices = torch.randint(0, 1 << index_bits, (3, num_elements), generator=generator, dtype=torch.int64)
    res_indices = None
    if res_bits:
        res_indices = torch.randint(
            0, 1 << res_bits, (3, num_elements), generator=generator, dtype=torch.int64
        )

    packed = pack_vptq_indices(indices, index_bits, res_indices=res_indices, res_bits=res_bits)
    expected = oracle_pack(
        indices.tolist(), index_bits, res_indices.tolist() if res_bits else None, res_bits
    )

    assert packed.shape == (3, vptq_packed_words(num_elements, index_bits + res_bits))
    assert packed.dtype == torch.int32
    # int32 words hold the raw little-endian bit pattern; compare unsigned.
    assert (packed.to(torch.int64) & 0xFFFFFFFF).tolist() == expected

    unpacked, unpacked_res = unpack_vptq_indices(packed, index_bits, num_elements, res_bits=res_bits)
    assert torch.equal(unpacked, indices)
    if res_bits:
        assert torch.equal(unpacked_res, res_indices)
    else:
        assert unpacked_res is None


def test_vptq_pack_boundary_values_and_padding():
    """Boundary codes, word-straddling elements and the zero tail padding."""

    index_bits, res_bits = 12, 4
    total_bits = index_bits + res_bits
    num_elements = 9  # 9 * 16 = 144 bits -> 5 words with 16 padding bits
    indices = torch.zeros((1, num_elements), dtype=torch.int64)
    res_indices = torch.zeros((1, num_elements), dtype=torch.int64)

    # smallest code, largest code, and the largest code in the last element
    indices[0, 0] = 0
    indices[0, 1] = (1 << index_bits) - 1
    indices[0, 2] = 1
    indices[0, -1] = (1 << index_bits) - 1
    res_indices[0, 0] = (1 << res_bits) - 1
    res_indices[0, 1] = 0
    res_indices[0, -1] = (1 << res_bits) - 1

    packed = pack_vptq_indices(indices, index_bits, res_indices=res_indices, res_bits=res_bits)
    assert (packed.to(torch.int64) & 0xFFFFFFFF).tolist() == oracle_pack(
        indices.tolist(), index_bits, res_indices.tolist(), res_bits
    )

    # tail padding bits must stay zero: only the 144 low bits may be set
    padding_bits = packed.shape[-1] * 32 - num_elements * total_bits
    assert padding_bits == 16
    last_word = int(packed[0, -1]) & 0xFFFFFFFF
    assert last_word >> (32 - padding_bits) == 0

    unpacked, unpacked_res = unpack_vptq_indices(packed, index_bits, num_elements, res_bits=res_bits)
    assert torch.equal(unpacked, indices)
    assert torch.equal(unpacked_res, res_indices)

    # codes outside the declared bit width are rejected instead of silently truncated
    with pytest.raises(ValueError):
        pack_vptq_indices(torch.full((1, 2), 1 << index_bits, dtype=torch.int64), index_bits)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_pack_bounds_validation_matches_cpu(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    valid = torch.tensor([[0, 3, 7]], dtype=torch.int64, device=device)
    packed = pack_vptq_indices(valid, 3)
    expected = pack_vptq_indices(valid.cpu(), 3)
    assert torch.equal(packed.cpu(), expected)

    with pytest.raises(ValueError, match="must be non-negative"):
        pack_vptq_indices(torch.tensor([[0, -1]], dtype=torch.int64, device=device), 3)
    with pytest.raises(ValueError, match="packing range"):
        pack_vptq_indices(torch.tensor([[0, 8]], dtype=torch.int64, device=device), 3)


@pytest.mark.parametrize(
    ("indices", "res_indices", "index_bits", "res_bits"),
    [
        ([[-1, 0]], [[0, 0]], 2, 2),
        ([[4, 0]], [[0, 0]], 2, 2),
        ([[0, 0]], [[0, 4]], 2, 2),
        ([[0, 0]], [[-1, 0]], 2, 2),
    ],
    ids=[
        "negative-main",
        "main-overflow-with-residual",
        "residual-overflow",
        "negative-residual",
    ],
)
def test_vptq_pack_rejects_out_of_range_index_streams(
    indices, res_indices, index_bits, res_bits
):
    """Each stream must fit its own field instead of spilling into the other."""

    with pytest.raises(ValueError, match="pack_vptq_indices"):
        pack_vptq_indices(
            torch.tensor(indices, dtype=torch.int64),
            index_bits,
            res_indices=torch.tensor(res_indices, dtype=torch.int64),
            res_bits=res_bits,
        )


def test_vptq_pack_empty_and_invalid():
    empty = pack_vptq_indices(torch.zeros((2, 0), dtype=torch.int64), 4)
    assert empty.shape == (2, 0)
    indices, res_indices = unpack_vptq_indices(empty, 4, 0, res_bits=0)
    assert indices.shape == (2, 0) and res_indices is None

    with pytest.raises(ValueError):
        pack_vptq_indices(torch.zeros((1, 2), dtype=torch.int64), 0)
    with pytest.raises(ValueError):
        pack_vptq_indices(torch.zeros((1, 2), dtype=torch.int64), 4, res_bits=2)


def test_vptq_pack_rejects_index_streams_wider_than_a_word():
    """A 32-bit word cannot hold an element that straddles two words."""

    indices = torch.zeros((1, 2), dtype=torch.int64)
    res_indices = torch.zeros((1, 2), dtype=torch.int64)

    with pytest.raises(ValueError):
        pack_vptq_indices(indices, 17, res_indices=res_indices, res_bits=16)
    with pytest.raises(ValueError):
        pack_vptq_indices(indices, 33)
    # exactly 32 bits per element is the widest supported stream
    packed = pack_vptq_indices(indices, 32)
    unpacked, _ = unpack_vptq_indices(packed, 32, 2)
    assert torch.equal(unpacked, indices)
    with pytest.raises(ValueError):
        unpack_vptq_indices(packed, 33, 2)


def _peak_rss_kib(field: str) -> int:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise KeyError(field)


def _reset_peak_rss() -> bool:
    # Writing 5 to clear_refs resets VmHWM to the current RSS (Linux >= 4.0).
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
            handle.write("5")
    except OSError:
        return False
    return True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc/self peak-RSS reset")
def test_vptq_pack_streams_words_without_per_bit_expansion():
    """Packing must not materialize one int64 per index bit (#5034).

    Expanding every index into `total_bits` int64 lanes allocates
    `2 * 8 * total_bits` bytes per index (256 B at the default 12+4 bits), and
    VPTQ finalizers run concurrently on the CPU worker pool, so a 8B
    `down_proj` crossed 5 GiB host RSS. The word-at-a-time packer needs a
    couple of int64 words per index instead; this bounds the peak so the
    regression cannot come back silently.
    """

    index_bits, res_bits = 12, 4
    total_bits = index_bits + res_bits
    # 4.2M indices: the shape of a 8B `down_proj` index set at vector_len 8,
    # scaled down so the test stays cheap once the fix is in place.
    rows, num_elements = 4096, 1024
    generator = torch.Generator().manual_seed(5034)
    indices = torch.randint(
        0, 1 << index_bits, (rows, num_elements), generator=generator, dtype=torch.int64
    )
    res_indices = torch.randint(
        0, 1 << res_bits, (rows, num_elements), generator=generator, dtype=torch.int64
    )

    gc.collect()
    if not _reset_peak_rss():
        pytest.skip("/proc/self/clear_refs is not writable")
    before = _peak_rss_kib("VmRSS")
    packed = pack_vptq_indices(
        indices, index_bits, res_indices=res_indices, res_bits=res_bits
    )
    extra = (_peak_rss_kib("VmHWM") - before) * 1024

    output_bytes = packed.numel() * packed.element_size()
    # The per-bit expansion needed ~1.1 GiB here (2 * 8 * total_bits per index);
    # the streaming packer measures ~76 MiB, dominated by its int64 accumulator.
    # 384 MiB keeps ~5x headroom over the streaming path and still fails the
    # expansion by 3x.
    assert extra < 384 * 2**20, (
        f"pack_vptq_indices raised peak RSS by {extra / 2**20:.1f} MiB for a "
        f"{output_bytes / 2**20:.1f} MiB output over {rows * num_elements} "
        f"indices at {total_bits} bits"
    )

    # The memory bound is only meaningful if the words are still correct.
    unpacked, unpacked_res = unpack_vptq_indices(
        packed, index_bits, num_elements, res_bits=res_bits
    )
    assert torch.equal(unpacked, indices)
    assert torch.equal(unpacked_res, res_indices)


def test_vptq_group_layout():
    """Group resolution mirrors the reference layout, including padding."""

    assert vptq_group_setting(64, npercent=0.0, group_size=-1, group_num=-1) == (0, 64, 1)
    assert vptq_group_setting(64, npercent=0.0, group_size=16, group_num=-1) == (0, 16, 4)
    # 64 - 1 outlier channels do not divide by 3: the remainder pads the outlier set
    assert vptq_group_setting(64, npercent=0.0, group_size=-1, group_num=3) == (1, 21, 3)

    outlier_size, group_size, group_num = vptq_group_setting(64, npercent=25.0, group_size=-1, group_num=2)
    assert (outlier_size, group_num) == (16, 2)
    assert outlier_size + group_size * group_num == 64

    assert vptq_group_for_column(0, outlier_size=16, group_size=24) == 0
    assert vptq_group_for_column(15, outlier_size=16, group_size=24) == 0
    assert vptq_group_for_column(16, outlier_size=16, group_size=24) == 1
    assert vptq_group_for_column(39, outlier_size=16, group_size=24) == 1
    assert vptq_group_for_column(40, outlier_size=16, group_size=24) == 2

    with pytest.raises(ValueError):
        vptq_group_setting(64, npercent=0.0, group_size=16, group_num=4)


def test_vptq_group_layout_without_outlier_codebook():
    """Without an outlier codebook the last group carries the remainder."""

    # `group_num` divides 64 - 4 = 60 evenly here, so nothing is padded
    assert vptq_group_setting(64, npercent=6.25, group_size=-1, group_num=4, enable_outlier=True) == (
        4,
        15,
        4,
    )
    # the same remainder is moved out of the outlier set when outliers are off
    assert vptq_group_setting(64, npercent=6.25, group_size=-1, group_num=4, enable_outlier=False) == (
        0,
        16,
        4,
    )
    # 65 channels over 4 groups: the last group is one channel short
    outlier_size, group_size, group_num = vptq_group_setting(
        65, npercent=0.0, group_size=-1, group_num=4, enable_outlier=False
    )
    assert (outlier_size, group_size, group_num) == (0, 17, 4)
    assert group_size * group_num >= 65
    assert vptq_group_for_column(64, outlier_size=outlier_size, group_size=group_size) == group_num


def test_vptq_group_num_cannot_exceed_available_channels():
    """An oversized `group_num` would create codebook groups without any channel."""

    # one channel per codebook is the smallest legal grouping
    assert vptq_group_setting(64, npercent=0.0, group_size=-1, group_num=64, enable_outlier=False) == (
        0,
        1,
        64,
    )
    with pytest.raises(ValueError, match="empty codebook groups"):
        vptq_group_setting(64, npercent=0.0, group_size=-1, group_num=65, enable_outlier=False)

    # with an outlier codebook the remainder moves into the outlier set, so the
    # limit applies to the channels left over after the outlier split
    outlier_size, group_size, group_num = vptq_group_setting(
        64, npercent=10.0, group_size=-1, group_num=57, enable_outlier=True
    )
    assert (outlier_size, group_size, group_num) == (7, 1, 57)
    with pytest.raises(ValueError, match="empty codebook groups"):
        vptq_group_setting(64, npercent=10.0, group_size=-1, group_num=58, enable_outlier=True)


@pytest.mark.parametrize(
    ("in_features", "requested_groups", "nonempty_groups", "group_size"),
    [(4, 3, 2, 2), (12, 5, 4, 3), (64, 63, 32, 2), (64, 31, 22, 3), (65, 64, 33, 2)],
)
def test_vptq_group_num_rejects_empty_trailing_groups_without_outlier_codebook(
    in_features, requested_groups, nonempty_groups, group_size
):
    """Both alternatives in the error must resolve to the same nonempty layout."""

    with pytest.raises(ValueError, match="empty codebook groups") as error:
        vptq_group_setting(
            in_features, npercent=0.0, group_size=-1,
            group_num=requested_groups, enable_outlier=False,
        )
    assert f"set `group_num={nonempty_groups}`" in str(error.value)
    assert f"`group_size={group_size}` with `group_num=-1`" in str(error.value)
    for settings in (
        {"group_num": nonempty_groups, "group_size": -1},
        {"group_num": -1, "group_size": group_size},
    ):
        assert vptq_group_setting(
            in_features, npercent=0.0, enable_outlier=False, **settings
        ) == (0, group_size, nonempty_groups)
    # Valid group counts are not a contiguous range: one group per channel
    # remains legal even when a smaller requested count would leave empty groups.
    assert vptq_group_setting(
        in_features, npercent=0.0, group_size=-1,
        group_num=in_features, enable_outlier=False,
    ) == (0, 1, in_features)
    # An enabled outlier codebook absorbs the remainder for the original count.
    outlier_size, width, count = vptq_group_setting(
        in_features, npercent=1.0, group_size=-1,
        group_num=requested_groups, enable_outlier=True,
    )
    assert width > 0 and count == requested_groups
    assert outlier_size + width * count == in_features


def test_vptq_group_layout_rejects_exactly_the_unoccupied_codebooks():
    """Enumerate channel ownership independently for every small group layout."""

    for in_features in range(1, 130):
        for requested_groups in range(1, in_features + 1):
            width, remainder = divmod(in_features, requested_groups)
            width += bool(remainder)
            owners = {column // width for column in range(in_features)}
            if owners != set(range(requested_groups)):
                with pytest.raises(ValueError, match="empty codebook groups"):
                    vptq_group_setting(
                        in_features, npercent=0.0, group_size=-1,
                        group_num=requested_groups, enable_outlier=False,
                    )
            else:
                assert vptq_group_setting(
                    in_features, npercent=0.0, group_size=-1,
                    group_num=requested_groups, enable_outlier=False,
                ) == (0, width, requested_groups)


@pytest.mark.parametrize("settings", [{"group_num": 22}, {"group_size": 3}], ids=["group-num", "group-size"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_suggested_group_layout_roundtrip(settings, dtype, device):
    """Suggested layouts preserve padded weights and inference on each runtime."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("An accelerator is required")
    weight, hessian = synthetic_problem(out_features=8, in_features=64, seed=26)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4], num_centroids=[-1, 4], num_res_centroids=[-1, 2],
        kmeans_iters=2, enable_norm=True, enable_perm=True, **settings,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    quantizer.layer.to(device)
    result, loss = quantizer.quantize_weight(
        weight.to(device=device, dtype=dtype), hessian.to(device), target_dtype=dtype,
    )
    assert math.isfinite(loss)
    assert (result.outlier_size, result.group_size, result.group_num) == (0, 3, 22)
    assert all(result.centroids[group] is not None for group in range(1, 23))

    module = build_module(qcfg, 64, 8, dtype=dtype).to(device)
    module.pack(linear=quantizer.layer, vptq_result=result)
    oracle_weight = oracle_reconstruct(result, module)
    assert torch.equal(module.dequantize(), result.quantized_weight)
    assert torch.equal(module.dequantize().float(), oracle_weight)
    activations = torch.linspace(-0.1, 0.1, 64, device=device, dtype=dtype).repeat(3, 1)
    expected = (activations.double() @ oracle_weight.double().t()).to(dtype)
    for _ in range(2):
        actual = module(activations)
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_vptq_empty_group_layout_fails_before_packing():
    """The quantizer and runtime module reject the layout before any packing."""

    qcfg = VPTQConfig(
        vector_lens=[-1, 1],
        num_centroids=[-1, 2],
        num_res_centroids=[-1, -1],
        npercent=0,
        group_num=3,
        kmeans_iters=2,
        block_size=4,
        percdamp=0.01,
    )
    weight, hessian = synthetic_problem(out_features=4, in_features=4, seed=25)
    quantizer = build_quantizer(weight, qcfg)
    with pytest.raises(ValueError, match="empty codebook groups"):
        quantizer.quantize_weight(weight, hessian)
    with pytest.raises(ValueError, match="empty codebook groups"):
        build_module(qcfg, 4, 4)


def test_vptq_group_num_equal_to_in_features_roundtrip():
    """`group_num == in_features` is legal and packs one codebook per channel."""

    weight, hessian = synthetic_problem(out_features=32, in_features=64, seed=24)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        group_num=64,
        kmeans_iters=4,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)
    assert all(result.centroids[cidx] is not None for cidx in range(1, 65))

    module = build_module(qcfg, 64, 32)
    module.pack(linear=quantizer.layer, vptq_result=result)
    dequantized = module.dequantize()
    assert dequantized.shape == weight.shape
    assert torch.equal(dequantized, result.quantized_weight)

    oversized = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        group_num=65,
        kmeans_iters=4,
    )
    with pytest.raises(ValueError, match="empty codebook groups"):
        build_module(oversized, 64, 32)
    with pytest.raises(ValueError, match="empty codebook groups"):
        build_quantizer(weight, oversized).quantize_weight(weight, hessian)


def test_vptq_outlier_codebook_resolution():
    """`npercent` alone does not enable the outlier codebook."""

    assert not vptq_outlier_enabled(npercent=0.0, outlier_vector_len=4, outlier_num_centroids=16)
    assert not vptq_outlier_enabled(npercent=10.0, outlier_vector_len=-1, outlier_num_centroids=16)
    assert not vptq_outlier_enabled(npercent=10.0, outlier_vector_len=4, outlier_num_centroids=-1)
    assert not vptq_outlier_enabled(npercent=10.0, outlier_vector_len=4, outlier_num_centroids=1)
    assert vptq_outlier_enabled(npercent=10.0, outlier_vector_len=4, outlier_num_centroids=16)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def test_vptq_config_defaults_and_roundtrip():
    qcfg = VPTQConfig()
    assert qcfg.method == METHOD.VPTQ and qcfg.format == FORMAT.VPTQ
    # 12-bit main index + 4-bit residual over 8-element vectors -> 2 bpw label
    assert qcfg.bits == 2
    # reference implementation weights codebook training by the Hessian diagonal
    assert qcfg.kmeans_mode == "hessian"

    payload = qcfg.to_dict()
    assert payload["method"] == METHOD.VPTQ.value
    assert payload["format"] == FORMAT.VPTQ.value

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, VPTQConfig)
    assert restored.vector_lens == qcfg.vector_lens
    assert restored.num_centroids == qcfg.num_centroids
    assert restored.num_res_centroids == qcfg.num_res_centroids
    assert restored.bits == qcfg.bits
    assert restored.quant_linear_init_kwargs() == qcfg.quant_linear_init_kwargs()


def test_vptq_config_validation():
    with pytest.raises(ValueError):
        VPTQConfig(vector_lens=[-1, 0])
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, 100])
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, 64], group_size=8, group_num=4)
    with pytest.raises(ValueError):
        VPTQConfig(npercent=10.0)
    with pytest.raises(ValueError):
        VPTQConfig(kmeans_mode="kmeans")


def test_vptq_config_derives_bits_from_codebooks():
    assert VPTQConfig(num_centroids=[-1, 256], num_res_centroids=[-1, -1], vector_lens=[-1, 8]).bits == 1
    assert VPTQConfig(num_centroids=[-1, 256], num_res_centroids=[-1, -1], vector_lens=[-1, 4]).bits == 2
    assert VPTQConfig(num_centroids=[-1, 65536], num_res_centroids=[-1, -1], vector_lens=[-1, 8]).bits == 2


def test_vptq_config_rejects_unusable_codebooks():
    """Configurations the packer or the runtime cannot represent must fail early."""

    # a single-entry codebook needs zero index bits, which cannot be packed
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, 1], num_res_centroids=[-1, -1], vector_lens=[-1, 4])
    with pytest.raises(ValueError, match=r"num_res_centroids\[1\].*at least 2"):
        VPTQConfig(num_centroids=[-1, 16], num_res_centroids=[-1, 1], vector_lens=[-1, 4])
    # more than 32 bits per element cannot fit the int32 word stream
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, 2**17], num_res_centroids=[-1, 2**16], vector_lens=[-1, 8])
    # the runtime has no outlier residual codebook
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, 64], num_res_centroids=[16, 16], vector_lens=[-1, 4])
    # `npercent` needs a real outlier codebook
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, -1], num_res_centroids=[-1, -1], vector_lens=[-1, 4], npercent=10.0)
    with pytest.raises(ValueError):
        VPTQConfig(num_centroids=[-1, 64], num_res_centroids=[-1, -1], vector_lens=[4, 8], npercent=10.0)


def test_vptq_config_rejects_one_entry_residual_on_reload():
    """A persisted one-entry residual codebook must not reload as disabled."""

    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
    )
    payload = qcfg.to_dict()
    payload["num_res_centroids"] = [-1, 1]
    with pytest.raises(ValueError, match=r"num_res_centroids\[1\].*at least 2"):
        QuantizeConfig.from_quant_config(payload)


def test_vptq_linear_rejects_one_entry_residual_codebook():
    """Direct runtime construction must not silently disable a requested residual stage."""

    with pytest.raises(ValueError, match=r"num_res_centroids\[1\].*at least 2"):
        VPTQLinear(
            bits=2,
            in_features=16,
            out_features=8,
            vector_lens=(-1, 4),
            num_centroids=(-1, 16),
            num_res_centroids=(-1, 1),
            dtype=torch.float32,
        )


def test_vptq_config_round_trip_keeps_group_size():
    """`group_size` must survive the saved payload so reloads rebuild the layout."""

    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        group_size=8,
    )
    payload = qcfg.to_dict()
    assert payload["group_size"] == 8

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, VPTQConfig)
    assert restored.group_size == 8
    assert restored.group_num == -1


def test_vptq_module_built_from_config_matches_quantizer_layout():
    """The kernel must be built with the group layout the quantizer used."""

    weight, hessian = synthetic_problem(out_features=32, in_features=64, seed=25)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        group_size=8,
        kmeans_iters=4,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)

    module = VPTQLinear(
        bits=qcfg.bits,
        # `create_quant_module` passes the generic fields explicitly and the
        # method-specific ones from `quant_linear_init_kwargs()`
        group_size=qcfg.group_size,
        desc_act=qcfg.desc_act,
        sym=qcfg.sym,
        in_features=weight.shape[1],
        out_features=weight.shape[0],
        bias=False,
        # the quantizer targeted the fp32 layer weight, so the kernel must store
        # its codebooks in the same dtype for a bit-exact round trip
        dtype=torch.float32,
        **qcfg.quant_linear_init_kwargs(),
    )
    assert module.group_size == 8
    assert module.group_num == 8
    module.pack(linear=quantizer.layer, vptq_result=result)
    assert torch.equal(module.dequantize(), result.quantized_weight)


# ---------------------------------------------------------------------------
# quantization -> module round trip
# ---------------------------------------------------------------------------
VPTQ_VARIANTS = [
    ("baseline", {}),
    ("group_num", {"group_num": 4}),
    ("group_size_remainder", {"group_size": 6}),
    ("group_num_remainder", {"group_num": 5}),
    ("perm", {"enable_perm": True}),
    ("norm", {"enable_norm": True}),
    ("residual", {"num_res_centroids": [-1, 16]}),
    ("outlier", {"npercent": 12.5, "vector_lens": [4, 8], "num_centroids": [16, 64]}),
    (
        "all",
        {
            "npercent": 12.5,
            "vector_lens": [4, 8],
            "num_centroids": [16, 64],
            "num_res_centroids": [-1, 8],
            "enable_perm": True,
            "enable_norm": True,
            "group_num": 2,
        },
    ),
]


@pytest.mark.parametrize(("variant", "overrides"), VPTQ_VARIANTS, ids=[item[0] for item in VPTQ_VARIANTS])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vptq_quantize_module_roundtrip(variant, overrides, dtype):
    """Codebooks + indices must rebuild exactly the quantizer's dense weight."""

    del variant
    weight, hessian = synthetic_problem()
    settings = {
        "num_centroids": [-1, 64],
        "num_res_centroids": [-1, -1],
        "vector_lens": [-1, 4],
        "kmeans_iters": 12,
        "block_size": 32,
    }
    settings.update(overrides)
    qcfg = VPTQConfig(**settings)
    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    result, loss = quantizer.quantize_weight(weight, hessian, target_dtype=dtype)

    assert math.isfinite(loss) and loss >= 0.0
    assert result.stats["fallback"] is False

    module = build_module(qcfg, weight.shape[1], weight.shape[0], dtype=dtype)
    module.pack(linear=quantizer.layer, vptq_result=result)

    dequantized = module.dequantize()
    assert dequantized.shape == weight.shape
    assert dequantized.dtype == dtype
    # quantizer reconstruction (vectorized) == module unpack+lookup == oracle
    assert torch.equal(dequantized, result.quantized_weight)
    assert torch.equal(dequantized.float(), oracle_reconstruct(result, module))


def test_vptq_forward_dequantizes_per_call_without_dense_cache(monkeypatch):
    weight, hessian = synthetic_problem(out_features=16, in_features=32, seed=99)
    qcfg = VPTQConfig(
        num_centroids=[-1, 32],
        num_res_centroids=[-1, -1],
        vector_lens=[-1, 4],
        kmeans_iters=4,
        block_size=16,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=torch.float32)
    result, _loss = quantizer.quantize_weight(
        weight,
        hessian,
        target_dtype=torch.float32,
    )
    module = build_module(
        qcfg,
        weight.shape[1],
        weight.shape[0],
        dtype=torch.float32,
    )
    module.pack(linear=quantizer.layer, vptq_result=result)
    module.post_init()
    module.eval()

    x = torch.randn(3, weight.shape[1], dtype=torch.float32)
    calls = 0
    dequantize = module.dequantize

    def counted_dequantize(*args, **kwargs):
        nonlocal calls
        calls += 1
        return dequantize(*args, **kwargs)

    monkeypatch.setattr(module, "dequantize", counted_dequantize)

    with torch.inference_mode():
        first = module(x)
        second = module(x)

    assert calls == 2
    assert not hasattr(module, "_dense_weight_cache")
    torch.testing.assert_close(second, first, rtol=0, atol=0)


VPTQ_ORACLE_VARIANTS = [
    ("baseline", {}),
    ("group_size_remainder", {"group_size": 6}),
    ("group_num", {"group_num": 4}),
    ("perm", {"enable_perm": True}),
    ("norm", {"enable_norm": True}),
    ("residual", {"num_res_centroids": [-1, 8]}),
    ("outlier", {"npercent": 12.5, "vector_lens": [4, 8], "num_centroids": [8, 32]}),
    (
        "all",
        {
            "npercent": 12.5,
            "vector_lens": [4, 8],
            "num_centroids": [8, 32],
            "num_res_centroids": [-1, 8],
            "enable_perm": True,
            "enable_norm": True,
            "group_num": 2,
        },
    ),
]


@pytest.mark.parametrize(
    ("variant", "overrides"),
    VPTQ_ORACLE_VARIANTS,
    ids=[item[0] for item in VPTQ_ORACLE_VARIANTS],
)
def test_vptq_quantizer_matches_independent_oracle(variant, overrides):
    """The complete quantizer must match an independent Torch reference exactly."""

    seed = 40 + [item[0] for item in VPTQ_ORACLE_VARIANTS].index(variant)
    weight, hessian = synthetic_problem(out_features=24, in_features=32, seed=seed)
    settings = {
        "num_centroids": [-1, 32],
        "num_res_centroids": [-1, -1],
        "vector_lens": [-1, 4],
        "kmeans_iters": 6,
        "kmeans_tol": 1e-12,
        "block_size": 16,
    }
    settings.update(overrides)
    qcfg = VPTQConfig(**settings)

    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)
    assert result.stats["fallback"] is False

    expected = oracle_vptq_quantize(weight, hessian, qcfg)
    assert (
        result.outlier_size,
        result.group_size,
        result.group_num,
    ) == (
        expected["outlier_size"],
        expected["group_size"],
        expected["group_num"],
    )

    for field in ("centroids", "res_centroids"):
        actual_map = getattr(result, field)
        expected_map = expected[field]
        assert set(actual_map) == set(expected_map)
        for cidx, expected_tensor in expected_map.items():
            actual_tensor = actual_map[cidx]
            if expected_tensor is None:
                assert actual_tensor is None
            else:
                assert actual_tensor is not None
                assert torch.allclose(
                    actual_tensor, expected_tensor, rtol=1e-6, atol=1e-6
                ), f"{field}[{cidx}] drift {float((actual_tensor - expected_tensor).abs().max())}"

    for field, gap_field in (("indices", "index_gaps"), ("res_indices", "res_index_gaps")):
        actual_map = getattr(result, field)
        expected_map = expected[field]
        assert set(actual_map) == set(expected_map)
        for cidx, expected_tensor in expected_map.items():
            actual_tensor = actual_map[cidx]
            if expected_tensor is None:
                assert actual_tensor is None
            else:
                assert actual_tensor is not None
                mismatch = actual_tensor != expected_tensor
                if bool(mismatch.any()):
                    # Two centroids whose squared distances differ only by
                    # float32 round-off can resolve either way. Accept a
                    # mismatch only at such a tie.
                    gaps = expected[gap_field][cidx]
                    assert torch.all(gaps[mismatch] <= 1e-6), (
                        f"{field}[{cidx}] mismatch at a non-tie position: "
                        f"max gap {float(gaps[mismatch].max())}"
                    )

    for field in ("weight_scale", "weight_bias", "perm"):
        actual_tensor = getattr(result, field)
        expected_tensor = expected[field]
        if expected_tensor is None:
            assert actual_tensor is None
        else:
            assert actual_tensor is not None
            assert torch.equal(actual_tensor, expected_tensor), field

    drift = (result.quantized_weight - expected["quantized_weight"]).abs()
    assert torch.allclose(
        result.quantized_weight, expected["quantized_weight"], rtol=1e-6, atol=1e-6
    ), f"quantized weight max drift {float(drift.max())}"


def test_vptq_norm_scale_clamp_matches_independent_oracle():
    """The normalization scale clamp must match the independent reference."""

    weight = torch.full((8, 16), 0.25)
    hessian = torch.eye(16, dtype=torch.float64)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 8],
        num_res_centroids=[-1, -1],
        enable_norm=True,
        kmeans_iters=2,
        kmeans_tol=1e-12,
        block_size=8,
    )

    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)
    assert result.stats["fallback"] is False

    expected = oracle_vptq_quantize(weight, hessian, qcfg)
    assert torch.allclose(result.weight_scale, expected["weight_scale"], rtol=1e-6, atol=1e-6)
    assert torch.allclose(
        result.quantized_weight,
        expected["quantized_weight"],
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("norm_dim", [0, 1])
def test_vptq_norm_rejects_unrepresentable_fp16_span(norm_dim):
    """Finite FP16 endpoints must not overflow the stored normalization scale."""

    weight = torch.zeros((8, 16), dtype=torch.float16)
    if norm_dim == 1:
        weight[:, 0] = -65504.0
        weight[:, 1] = 65504.0
    else:
        weight[0, :] = -65504.0
        weight[1, :] = 65504.0
    hessian = torch.eye(16, dtype=torch.float64)
    qcfg = VPTQConfig(
        num_centroids=[-1, 16],
        vector_lens=[-1, 4],
        kmeans_iters=2,
        enable_norm=True,
        norm_dim=norm_dim,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=torch.float16)

    with pytest.raises(ValueError, match="normalization scale cannot be represented"):
        quantizer.quantize_weight(weight, hessian, target_dtype=torch.float16)


@pytest.mark.parametrize("norm_dim", [0, 1])
def test_vptq_norm_rejects_fp16_scale_underflow(norm_dim):
    """A zero span clamped to FP16 must fail instead of dividing by zero."""

    weight = torch.zeros((8, 16), dtype=torch.float16)
    hessian = torch.eye(16, dtype=torch.float64)
    qcfg = VPTQConfig(
        num_centroids=[-1, 16],
        vector_lens=[-1, 4],
        kmeans_iters=2,
        enable_norm=True,
        norm_dim=norm_dim,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=torch.float16)

    with pytest.raises(ValueError, match="normalization scale cannot be represented"):
        quantizer.quantize_weight(weight, hessian, target_dtype=torch.float16)


@pytest.mark.parametrize("norm_dim", [0, 1])
def test_vptq_norm_accepts_max_representable_fp16_span(norm_dim):
    """The largest representable FP16 span must still quantize and pack cleanly."""

    weight = (
        torch.linspace(-1.0, 1.0, 8 * 16, dtype=torch.float32)
        .reshape(8, 16)
        .to(torch.float16)
    )
    if norm_dim == 1:
        weight[:, 0] = -32752.0
        weight[:, 1] = 32752.0
    else:
        weight[0, :] = -32752.0
        weight[1, :] = 32752.0
    hessian = torch.eye(16, dtype=torch.float64)
    qcfg = VPTQConfig(
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        vector_lens=[-1, 4],
        kmeans_iters=2,
        enable_norm=True,
        norm_dim=norm_dim,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=torch.float16, use_fallback=False)
    result, loss = quantizer.quantize_weight(
        weight, hessian, target_dtype=torch.float16
    )

    assert math.isfinite(loss)
    assert torch.isfinite(result.quantized_weight).all()
    assert torch.isfinite(result.weight_scale).all()
    assert bool((result.weight_scale > 0).all())
    assert torch.isfinite(result.weight_bias).all()
    assert torch.isfinite(result.centroids[1]).all()

    module = build_module(qcfg, 16, 8, dtype=torch.float16, register_buffers=False)
    module.pack(linear=quantizer.layer, vptq_result=result)
    assert torch.isfinite(module.weight_scale).all()
    assert torch.isfinite(module.dequantize()).all()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_vptq_rejects_nonfinite_weight(bad_value):
    """Non-finite source weights must fail before quantization can hide them."""

    weight = torch.randn(8, 16)
    weight[0, 0] = bad_value
    hessian = torch.eye(16, dtype=torch.float64)
    qcfg = VPTQConfig(
        num_centroids=[-1, 16],
        vector_lens=[-1, 4],
        kmeans_iters=2,
        enable_norm=False,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg)

    with pytest.raises(ValueError, match="weight contains non-finite values"):
        quantizer.quantize_weight(weight, hessian)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_vptq_rejects_nonfinite_hessian(bad_value):
    """Non-finite calibration Hessians must fail instead of silently falling back."""

    weight = torch.randn(8, 16)
    hessian = torch.eye(16, dtype=torch.float64)
    hessian[0, 1] = bad_value
    hessian[1, 0] = bad_value
    qcfg = VPTQConfig(
        num_centroids=[-1, 16],
        vector_lens=[-1, 4],
        kmeans_iters=2,
        enable_norm=False,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg)

    with pytest.raises(ValueError, match="Hessian contains non-finite values"):
        quantizer.quantize_weight(weight, hessian)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("weight_scale", "weight_scale"),
        ("weight_bias", "weight_bias"),
        ("codebook", "codebook for group 1"),
        ("quantized_weight", "quantized_weight"),
        ("loss", "loss.*must be finite"),
    ],
)
def test_vptq_pack_rejects_nonfinite_result_without_mutating_module(field, message):
    """Directly constructed non-finite results must not replace packed buffers."""

    generator = torch.Generator().manual_seed(901)
    weight = torch.randn(8, 16, generator=generator).to(torch.float16) * 0.1
    hessian = torch.eye(16, dtype=torch.float64)
    qcfg = VPTQConfig(
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        vector_lens=[-1, 4],
        kmeans_iters=2,
        enable_norm=True,
        norm_dim=1,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=torch.float16)
    result, loss = quantizer.quantize_weight(
        weight, hessian, target_dtype=torch.float16
    )
    result.stats["loss"] = loss

    module = build_module(qcfg, 16, 8, dtype=torch.float16)
    module.pack(linear=quantizer.layer, vptq_result=result)
    before = {
        name: tensor.detach().clone()
        for name, tensor in module.named_buffers()
    }

    bad = copy.deepcopy(result)
    if field == "weight_scale":
        bad.weight_scale = bad.weight_scale.clone()
        bad.weight_scale[0] = float("inf")
    elif field == "weight_bias":
        bad.weight_bias = bad.weight_bias.clone()
        bad.weight_bias[0] = float("inf")
    elif field == "codebook":
        bad.centroids[1] = bad.centroids[1].clone()
        bad.centroids[1][0, 0] = float("inf")
    elif field == "quantized_weight":
        bad.quantized_weight = bad.quantized_weight.clone()
        bad.quantized_weight[0, 0] = float("inf")
    elif field == "loss":
        bad.stats["loss"] = float("inf")
    else:
        raise AssertionError(f"unknown field {field}")

    with pytest.raises(ValueError, match=message):
        module.pack(linear=quantizer.layer, vptq_result=bad)

    for name, tensor in module.named_buffers():
        assert torch.equal(tensor, before[name]), name


def test_vptq_codebook_larger_than_available_vectors():
    """A codebook bigger than the vector count keeps its configured size.

    Small layers (e.g. `k_proj`/`v_proj` with a 65536-entry codebook) have
    fewer weight sub-vectors than codebook entries. The learned codebook must
    still be stored at the configured size, otherwise `pack()` cannot load it
    into the module whose buffers follow the configuration.
    """

    weight, hessian = synthetic_problem(out_features=16, in_features=64)
    qcfg = VPTQConfig(
        vector_lens=[-1, 8],
        num_centroids=[-1, 256],
        num_res_centroids=[-1, -1],
        kmeans_iters=4,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)

    # 64 columns * ceil(16 / 8) = 128 vectors, i.e. fewer than 256 centroids
    assert result.centroids[1].shape == (256, 8)
    assert result.indices[1].shape == (2, 64)

    module = build_module(qcfg, weight.shape[1], weight.shape[0])
    module.pack(linear=quantizer.layer, vptq_result=result)
    dequantized = module.dequantize()
    assert dequantized.shape == weight.shape
    assert torch.equal(dequantized, result.quantized_weight)
    assert torch.equal(dequantized.float(), oracle_reconstruct(result, module))
    # every vector owns a centroid, so only k-means rounding remains
    assert (dequantized - weight).abs().max().item() < 1e-6


def test_vptq_outlier_indices_beyond_int16_survive_pack():
    """Outlier codes above 32767 must not wrap in the outlier index buffer."""

    in_features, out_features = 8, 4
    qcfg = VPTQConfig(
        vector_lens=[1, 4],
        num_centroids=[65536, 16],
        num_res_centroids=[-1, -1],
        npercent=50.0,
    )
    module = build_module(qcfg, in_features, out_features)
    assert module.enable_outlier

    generator = torch.Generator().manual_seed(13)
    outlier_centroids = torch.randn(65536, 1, generator=generator)
    main_centroids = torch.randn(16, 4, generator=generator)
    outlier_indices = torch.tensor(
        [[40000, 1, 2, 3], [65000, 5, 6, 7], [1, 2, 3, 4], [2, 3, 4, 5]],
        dtype=torch.int64,
    )
    result = VPTQQuantResult(
        centroids={0: outlier_centroids, 1: main_centroids},
        indices={0: outlier_indices, 1: torch.zeros(1, module.group_size, dtype=torch.int64)},
        res_centroids={0: None, 1: None},
        res_indices={0: None, 1: None},
        outlier_size=module.outlier_size,
        group_size=module.group_size,
        group_num=module.group_num,
        index_bits=module.index_bits,
        res_index_bits=0,
    )
    module.pack(vptq_result=result)
    assert module.outlier_indices.dtype == torch.int32

    dequantized = module.dequantize()
    expected_outlier = outlier_centroids[outlier_indices].squeeze(-1)
    assert torch.equal(dequantized[:, : module.outlier_size], expected_outlier)


def test_vptq_group_padding_columns_are_dropped():
    """A partial last group must not widen the dequantized weight."""

    weight, hessian = synthetic_problem(out_features=32, in_features=100, seed=21)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        group_size=16,
        kmeans_iters=4,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)

    module = build_module(qcfg, weight.shape[1], weight.shape[0])
    # 7 groups of 16 channels cover 112 columns, i.e. 12 padding columns
    assert module.group_num * module.group_size == 112
    module.pack(linear=quantizer.layer, vptq_result=result)

    dequantized = module.dequantize()
    assert dequantized.shape == weight.shape
    assert torch.equal(dequantized, result.quantized_weight)
    assert torch.equal(dequantized.float(), oracle_reconstruct(result, module))
    assert module(torch.randn(3, weight.shape[1])).shape == (3, weight.shape[0])


def test_vptq_group_num_remainder_without_outlier_codebook():
    """`group_num` must not move leftover channels into a disabled outlier codebook."""

    weight, hessian = synthetic_problem(out_features=32, in_features=65, seed=22)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        group_num=4,
        kmeans_iters=4,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)

    module = build_module(qcfg, weight.shape[1], weight.shape[0])
    assert module.outlier_size == 0
    # 4 groups of 17 channels cover 68 columns, i.e. 3 padding columns
    assert module.group_num * module.group_size == 68
    module.pack(linear=quantizer.layer, vptq_result=result)

    dequantized = module.dequantize()
    assert dequantized.shape == weight.shape
    assert torch.equal(dequantized, result.quantized_weight)
    assert torch.equal(dequantized.float(), oracle_reconstruct(result, module))


def test_vptq_zero_hessian_uses_hessian_free_fallback():
    """A module with no calibration traffic keeps its weights instead of zeroing them."""

    weight, _hessian = synthetic_problem(out_features=16, in_features=32, seed=23)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        kmeans_iters=8,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, loss = quantizer.quantize_weight(weight, torch.zeros(32, 32, dtype=torch.float64))

    assert result.stats["fallback"] is True
    assert math.isfinite(loss)
    assert result.quantized_weight.abs().max().item() > 0

    # the fallback is plain vector quantization: every sub-vector of the
    # original weight lands on its nearest codebook entry, with no Hessian
    # error compensation between columns
    codebook = result.centroids[1].float()
    vectors, _ = _matrix_to_vectors(weight, 4)
    quantized_vectors, _ = _matrix_to_vectors(result.quantized_weight.float(), 4)
    error = ((quantized_vectors - vectors) ** 2).sum(dim=1)
    nearest = ((vectors.unsqueeze(1) - codebook.unsqueeze(0)) ** 2).sum(dim=-1).min(dim=1).values
    assert torch.allclose(error, nearest, atol=1e-5)

    module = build_module(qcfg, weight.shape[1], weight.shape[0])
    module.pack(linear=quantizer.layer, vptq_result=result)
    assert torch.equal(module.dequantize(), result.quantized_weight)


def test_vptq_hessian_usability_rejects_zero_and_nonfinite():
    """The combined device predicate must preserve the Hessian validity rules."""

    assert VPTQ._hessian_is_usable(torch.eye(4, dtype=torch.float64))
    assert not VPTQ._hessian_is_usable(torch.zeros(4, 4, dtype=torch.float64))

    nan_hessian = torch.eye(4, dtype=torch.float64)
    nan_hessian[0, 0] = float("nan")
    assert not VPTQ._hessian_is_usable(nan_hessian)

    inf_hessian = torch.eye(4, dtype=torch.float64)
    inf_hessian[0, 1] = float("inf")
    assert not VPTQ._hessian_is_usable(inf_hessian)


def test_vptq_weighted_kmeans_tiny_weights_keep_their_mean():
    """A non-empty bucket must divide by its real total weight, not `_EPS`.

    Scaling every sample weight by the same positive constant cannot change
    the minimizer. Clamping the divisor to `_EPS` broke that: one sample per
    bucket with weight `1e-14` became `1e-14 * x / 1e-12 = 0.01 * x` instead
    of `x`.
    """

    data = torch.tensor([[1.0], [3.0]])
    # seed 17 draws `permutation == [1, 0]`, so centroid 0 starts at `3.0`
    # and keeps the sample `3.0`, while centroid 1 keeps `1.0`.
    expected = [3.0, 1.0]

    for scale in (1.0, 1e-9, 1e-14, 1e-20):
        centroids, assignment = _weighted_kmeans(
            data,
            2,
            torch.full((2,), scale),
            iters=1,
            tol=0.0,
            seed=17,
        )
        assert assignment.tolist() == [1, 0]
        assert centroids.flatten().tolist() == expected, f"weight scale {scale}"

    # The same invariance must hold for buckets that mix several vectors.
    generator = torch.Generator().manual_seed(7)
    data = torch.randn(64, 4, generator=generator) * 10.0
    weights = torch.rand(64, generator=generator) + 0.5
    reference, reference_assignment = _weighted_kmeans(
        data, 8, weights, iters=6, tol=0.0, seed=3
    )
    for scale in (1e-8, 1e-14, 1e-20):
        scaled, scaled_assignment = _weighted_kmeans(
            data, 8, weights * scale, iters=6, tol=0.0, seed=3
        )
        assert torch.equal(scaled_assignment, reference_assignment)
        torch.testing.assert_close(scaled, reference, rtol=1e-5, atol=1e-5)


def test_vptq_weighted_kmeans_keeps_empty_buckets_and_handles_subnormals():
    """Zero-weight buckets keep their centroid; subnormal weights stay finite."""

    data = torch.tensor([[1.0], [3.0]])

    # All weights zero: every bucket is empty and must retain its initialized
    # centroid instead of producing a NaN or collapsing to zero.
    initialized, _ = _weighted_kmeans(data, 2, None, iters=1, tol=0.0, seed=17)
    centroids, _ = _weighted_kmeans(
        data, 2, torch.zeros(2), iters=4, tol=0.0, seed=17
    )
    assert torch.equal(centroids, initialized)
    assert torch.isfinite(centroids).all()

    # A subnormal total weight would underflow `w * x` before the division
    # could cancel the scale; the bucket must still report its own samples.
    subnormal = [3.0, 1.0]
    for scale in (1e-40, 1e-44):
        centroids, _ = _weighted_kmeans(
            data, 2, torch.full((2,), scale), iters=1, tol=0.0, seed=17
        )
        assert torch.isfinite(centroids).all()
        assert centroids.flatten().tolist() == subnormal, f"weight scale {scale}"


def test_vptq_tiny_hessian_group_keeps_exact_vectors():
    """The full quantizer must not shrink a group whose Hessian is tiny.

    The global Hessian mean is normalized to one, so a group with a tiny but
    positive diagonal keeps tiny k-means weights even though the layer as a
    whole looks ordinary. With one vector per centroid the codebook must
    reproduce the weight exactly and the loss must stay zero.
    """

    weight = torch.tensor([[1.0, 3.0, 5.0, 7.0]]).repeat(4, 1)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 2],
        num_res_centroids=[-1, -1],
        group_size=2,
        kmeans_mode="hessian",
        enable_norm=False,
        enable_perm=False,
        kmeans_iters=1,
        kmeans_tol=1e-9,
        kmeans_seed=17,
        block_size=4,
        percdamp=0.01,
    )

    for diagonal in ([1.0, 1.0, 1.0, 1.0], [1e-14, 1e-14, 1.0, 1.0]):
        hessian = torch.diag(torch.tensor(diagonal, dtype=torch.float64))
        result, loss = build_quantizer(weight, qcfg).quantize_weight(weight, hessian)
        assert result.stats["fallback"] is False
        torch.testing.assert_close(result.quantized_weight, weight, rtol=1e-6, atol=1e-6)
        assert loss == 0.0, f"diagonal {diagonal}"

        # The tiny group's codebook must hold the samples themselves.
        assert result.centroids[1] is not None
        torch.testing.assert_close(
            result.centroids[1].sort(dim=0).values,
            torch.tensor([[1.0, 1.0, 1.0, 1.0], [3.0, 3.0, 3.0, 3.0]]),
            rtol=1e-6,
            atol=1e-6,
        )


def test_vptq_weighted_kmeans_defers_inertia_read_until_after_update():
    """The convergence read must not block the independent centroid update."""

    ops = []

    class Recorder(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops.append(str(func))
            return func(*args, **(kwargs or {}))

    data = torch.randn(32, 4)
    weights = torch.rand(32)
    with Recorder():
        centroids, assignment = _weighted_kmeans(
            data,
            8,
            weights,
            iters=2,
            tol=0.0,
            seed=0,
        )

    assert centroids.shape == (8, 4)
    assert assignment.shape == (32,)
    inertia_read = ops.index("aten._local_scalar_dense.default")
    # The centroid update ends by scattering the segment sums into the result;
    # the deterministic reduction no longer uses ``index_add_``.
    centroid_update = ops.index("aten.index_put_.default")
    assert inertia_read > centroid_update


def _legacy_weighted_kmeans(data, num_centroids, weights, *, iters, tol, seed):
    """The pre-fix Lloyd update: a separate segment sum for sums and counts.

    Kept as the reference for the shared-plan refactor. It reuses the same
    public :func:`_deterministic_segment_sum` primitive but builds the stable
    sort and ``bincount`` for every reduction, so any change in the reduction
    order or bucket arithmetic shows up as a bitwise difference.
    """

    num_rows = data.shape[0]
    generator = torch.Generator(device=data.device)
    generator.manual_seed(int(seed))
    permutation = torch.randperm(num_rows, generator=generator, device=data.device)
    if num_centroids <= num_rows:
        init_index = permutation[:num_centroids]
    else:
        repeats = (num_centroids + num_rows - 1) // num_rows
        init_index = permutation.repeat(repeats)[:num_centroids]
    centroids = data[init_index].clone()

    if weights is None:
        weights = torch.ones(num_rows, dtype=data.dtype, device=data.device)
    else:
        weights = weights.to(dtype=data.dtype, device=data.device)

    previous_inertia = None
    for _ in range(max(1, int(iters))):
        assignment, residual = _chunked_assign(data, centroids)
        inertia = (residual.double() * weights.double()).sum()

        counts = vptq_module._deterministic_segment_sum(num_centroids, assignment, weights)
        empty = counts <= 0
        divisor = torch.where(empty, torch.ones_like(counts), counts)
        tiny = ~empty & (counts < torch.finfo(counts.dtype).tiny)
        if bool(tiny.any()):
            factor = torch.where(
                tiny,
                divisor.reciprocal().clamp(max=torch.finfo(counts.dtype).max),
                torch.ones_like(counts),
            )
            weighted = data * (weights * factor[assignment]).unsqueeze(1)
            divisor = divisor * factor
        else:
            weighted = data * weights.unsqueeze(1)
        sums = vptq_module._deterministic_segment_sum(num_centroids, assignment, weighted)
        updated = sums / divisor.unsqueeze(1)
        centroids = torch.where(empty.unsqueeze(1), centroids, updated)

        inertia = float(inertia.item())
        if previous_inertia is not None:
            denominator = max(abs(previous_inertia), vptq_module._EPS)
            if abs(previous_inertia - inertia) <= tol * denominator:
                break
        previous_inertia = inertia

    return centroids, assignment


def test_vptq_weighted_kmeans_builds_one_segment_plan_per_iteration():
    """Both Lloyd reductions must share one stable sort and one ``bincount``.

    ``sums`` and ``counts`` reduce the same assignment, so the second reduction
    used to re-sort the index and recount the buckets for nothing. The op
    counts pin the sharing, and the bitwise comparison pins that the shared plan
    did not change the reduction order.
    """

    ops = []

    class Recorder(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops.append(str(func))
            return func(*args, **(kwargs or {}))

    generator = torch.Generator().manual_seed(0)
    data = torch.randn(4096, 4, generator=generator)
    weights = torch.rand(4096, generator=generator)
    iters = 2

    with Recorder():
        centroids, assignment = _weighted_kmeans(
            data, 32, weights, iters=iters, tol=0.0, seed=0
        )

    # ``argsort(stable=True)`` lowers to ``aten.sort.stable`` on some Torch
    # builds, so both spellings count as the single stable sort.
    sorts = sum(
        op.startswith("aten.argsort") or op == "aten.sort.stable" for op in ops
    )
    counts = ops.count("aten.bincount.default")
    reductions = ops.count("aten.segment_reduce.default")
    assert sorts == iters, f"{sorts} sorts for {iters} iterations: {ops}"
    assert counts == iters, f"{counts} bincounts for {iters} iterations: {ops}"
    assert reductions == 2 * iters

    reference_centroids, reference_assignment = _legacy_weighted_kmeans(
        data, 32, weights, iters=iters, tol=0.0, seed=0
    )
    assert torch.equal(centroids, reference_centroids)
    assert torch.equal(assignment, reference_assignment)


@pytest.mark.parametrize("num_centroids", [16, 32, 64, 257])
@pytest.mark.parametrize("with_weights", [False, True])
def test_vptq_weighted_kmeans_matches_legacy_reduction_bitwise(num_centroids, with_weights):
    """Shared-plan k-means must be bitwise identical to the two-reduction path."""

    generator = torch.Generator().manual_seed(7)
    data = torch.randn(2048, 4, generator=generator)
    weights = torch.rand(2048, generator=generator) if with_weights else None

    centroids, assignment = _weighted_kmeans(
        data, num_centroids, weights, iters=6, tol=1e-9, seed=3
    )
    legacy_centroids, legacy_assignment = _legacy_weighted_kmeans(
        data, num_centroids, weights, iters=6, tol=1e-9, seed=3
    )

    assert centroids.shape == (num_centroids, 4)
    assert torch.equal(centroids, legacy_centroids)
    assert torch.equal(assignment, legacy_assignment)


def test_vptq_segment_plan_reuses_one_sort_for_both_reductions():
    """The plan primitive must reproduce both standalone reductions exactly."""

    generator = torch.Generator().manual_seed(11)
    index = torch.randint(0, 97, (3000,), generator=generator)
    vectors = torch.randn(3000, 4, generator=generator)
    weights = torch.rand(3000, generator=generator)

    plan = vptq_module._segment_plan(97, index)
    assert torch.equal(
        vptq_module._segment_sum_with_plan(plan, vectors),
        vptq_module._deterministic_segment_sum(97, index, vectors),
    )
    assert torch.equal(
        vptq_module._segment_sum_with_plan(plan, weights),
        vptq_module._deterministic_segment_sum(97, index, weights),
    )

    empty_plan = vptq_module._segment_plan(5, torch.empty(0, dtype=torch.long))
    assert torch.equal(
        vptq_module._segment_sum_with_plan(empty_plan, torch.empty(0, 4)),
        torch.zeros(5, 4),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA/HIP device")
def test_vptq_weighted_kmeans_gpu_deterministic():
    """GPU _weighted_kmeans must produce bit-identical centroids across runs (#4137)."""

    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(42)
    data = torch.randn(5000, 8, generator=generator, device=device, dtype=torch.float32)
    weights = torch.rand(5000, generator=generator, device=device, dtype=torch.float32)

    c1, a1 = _weighted_kmeans(data, 64, weights, iters=10, tol=1e-5, seed=0)
    c2, a2 = _weighted_kmeans(data, 64, weights, iters=10, tol=1e-5, seed=0)

    assert torch.equal(c1, c2)
    assert torch.equal(a1, a2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA/HIP device")
def test_vptq_gpu_quantization_is_deterministic():
    """Quantizing the same layer twice on GPU must yield identical results (#4137)."""

    device = torch.device("cuda:0")
    weight, hessian = synthetic_problem(out_features=64, in_features=128, seed=42)
    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 4],
        kmeans_iters=12,
        enable_norm=True,
        enable_perm=True,
    )

    quantizer1 = build_quantizer(weight, qcfg, dtype=torch.float16)
    quantizer1.layer.to(device)
    res1, _ = quantizer1.quantize_weight(
        weight.to(device=device, dtype=torch.float16), hessian.to(device), target_dtype=torch.float16
    )

    quantizer2 = build_quantizer(weight, qcfg, dtype=torch.float16)
    quantizer2.layer.to(device)
    res2, _ = quantizer2.quantize_weight(
        weight.to(device=device, dtype=torch.float16), hessian.to(device), target_dtype=torch.float16
    )

    assert torch.equal(res1.indices[1], res2.indices[1])
    assert torch.equal(res1.res_indices[1], res2.res_indices[1])
    assert torch.equal(res1.centroids[1], res2.centroids[1])
    assert torch.equal(res1.res_centroids[1], res2.res_centroids[1])
    assert torch.equal(res1.quantized_weight, res2.quantized_weight)


def test_vptq_partial_dead_hessian_matches_oracle():
    """Dead channels must be neutralized without changing the oracle result."""

    weight, hessian = synthetic_problem(out_features=16, in_features=32, seed=25)
    dead = torch.tensor([1, 7, 19])
    hessian[dead, :] = 0.0
    hessian[:, dead] = 0.0
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        kmeans_iters=4,
        block_size=8,
    )

    result, loss = build_quantizer(weight, qcfg).quantize_weight(weight, hessian)
    expected = oracle_vptq_quantize(weight, hessian, qcfg)

    assert math.isfinite(loss)
    assert torch.allclose(
        result.quantized_weight,
        expected["quantized_weight"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_vptq_hessian_weighted_error_accumulates_chunks_on_device(monkeypatch):
    """Chunked loss accumulation must match a single independent float64 oracle."""

    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(17, 9, generator=generator, dtype=torch.float64)
    quantized = weight + torch.randn(
        17, 9, generator=generator, dtype=torch.float64
    ) * 0.01
    hessian = torch.randn(9, 9, generator=generator, dtype=torch.float64)
    hessian = hessian @ hessian.mT

    delta = quantized - weight
    expected_error = ((delta @ hessian) * delta).sum()
    expected_weight = ((weight @ hessian) * weight).sum()
    expected = float(expected_error / max(abs(float(expected_weight)), 1e-12))

    monkeypatch.setattr(vptq_module, "_LOSS_CHUNK_BYTES", 9 * 8 * 2)
    actual = VPTQ.hessian_weighted_error(
        weight_original=weight,
        quantized=quantized,
        hessian=hessian,
    )

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_vptq_fallback_threshold_switches_to_hessian_free_vq():
    """The configured `fallback` threshold must switch low-coverage modules."""

    weight, hessian = synthetic_problem(out_features=16, in_features=32, seed=24)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        kmeans_iters=8,
    )

    low_sample = build_quantizer(weight, qcfg)
    low_sample.fallback = Fallback(threshold="50%")
    low_sample.expected_nsamples = 10000.0
    low_sample.nsamples = 10
    low_sample_result, _ = low_sample.quantize_weight(weight, hessian)
    assert low_sample_result.stats["fallback"] is True

    covered = build_quantizer(weight, qcfg)
    covered.fallback = Fallback(threshold="50%")
    covered.expected_nsamples = 10000.0
    covered.nsamples = 9000
    covered_result, _ = covered.quantize_weight(weight, hessian)
    assert covered_result.stats["fallback"] is False

    # the Hessian-aware path must win on the Hessian metric it optimizes
    low_sample_loss = VPTQ.hessian_weighted_error(
        weight_original=weight, quantized=low_sample_result.quantized_weight, hessian=hessian
    )
    covered_loss = VPTQ.hessian_weighted_error(
        weight_original=weight, quantized=covered_result.quantized_weight, hessian=hessian
    )
    assert covered_loss < low_sample_loss


def test_vptq_residual_reduces_hessian_error():
    """The residual codebook must not increase the reconstruction error."""

    weight, hessian = synthetic_problem()
    base = VPTQConfig(
        num_centroids=[-1, 16], num_res_centroids=[-1, -1], vector_lens=[-1, 4], kmeans_iters=12
    )
    with_residual = VPTQConfig(
        num_centroids=[-1, 16],
        num_res_centroids=[-1, 16],
        vector_lens=[-1, 4],
        kmeans_iters=12,
    )

    base_result, base_loss = build_quantizer(weight, base).quantize_weight(weight, hessian)
    residual_result, residual_loss = build_quantizer(
        weight, with_residual
    ).quantize_weight(weight, hessian)
    assert base_result.stats["fallback"] is False
    assert residual_result.stats["fallback"] is False
    assert residual_loss < base_loss


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_screen_uses_its_bound_precision_under_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 autocast")
    generator = torch.Generator(device=device).manual_seed(8441)
    centers = torch.randn(4096, 8, device=device, generator=generator)
    spans = torch.randn(4096, 8, device=device, generator=generator) * 0.04
    codebook = torch.stack((centers - spans, centers + spans), dim=1).reshape(-1, 8).bfloat16().float()
    vectors = centers[:160] + spans[:160] * 0.012
    expected = (vectors.double()[:, None] - codebook.double()[None]).square().sum(-1).argmin(-1)
    source = torch.nn.Linear(1, vectors.numel(), bias=False, device=device)
    solver = VPTQ(source, VPTQConfig(vector_lens=[-1, 8], num_centroids=[-1, 8192]))
    solver._outlier_size = 0
    solver._group_size = 1

    for enabled in (False, True):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=enabled):
            quantized, _, indices, _ = solver._vptq_pass(
                weight=vectors.reshape(-1, 1),
                inv_hessian=torch.eye(1, device=device),
                group_bounds=[(0, 0), (0, 1)],
                vector_lens=(-1, 8),
                centroids={1: codebook},
                res_centroids=None,
                enable_residual=False,
            )
        torch.testing.assert_close(indices[1][:, 0], expected, rtol=0, atol=0)
        torch.testing.assert_close(quantized.reshape_as(vectors), codebook[expected], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_feedback_retains_fp32_under_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 autocast")
    generator = torch.Generator(device=device).manual_seed(47)
    weight = torch.randn(16, 3, generator=generator, device=device)
    factor = torch.tensor([[1.0, 0.219, 0.413], [0.0, 1.0, 0.619], [0.0, 0.0, 1.0]], device=device)
    centroids = torch.randn(8, 4, generator=generator, device=device)
    source = torch.nn.Linear(3, 16, bias=False, device=device)
    solver = VPTQ(source, VPTQConfig(vector_lens=[-1, 4], num_centroids=[-1, 8], block_size=2))
    solver._outlier_size = 0
    solver._group_size = 3

    def run(enabled):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=enabled):
            quantized, errors, indices, _ = solver._vptq_pass(
                weight=weight, inv_hessian=factor, group_bounds=[(0, 0), (0, 3)], vector_lens=(-1, 4),
                centroids={1: centroids}, res_centroids=None, enable_residual=False,
            )
        return quantized, errors, indices[1]

    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_vptq_nearest_centroid_tie_breaks_to_lower_index():
    """An exact tie must pick the lower codebook index; one ULP must not."""

    codebook = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])

    tie = torch.tensor([[0.5, 0.0]])
    assignment, _ = _chunked_assign(tie, codebook)
    assert int(assignment[0]) == 0
    assert int(oracle_assign(tie, codebook)[0][0]) == 0

    below = torch.tensor([[0.5 - 1e-6, 0.0]])
    above = torch.tensor([[0.5 + 1e-6, 0.0]])
    assert int(_chunked_assign(below, codebook)[0][0]) == 0
    assert int(_chunked_assign(above, codebook)[0][0]) == 1
    assert int(oracle_assign(below, codebook)[0][0]) == 0
    assert int(oracle_assign(above, codebook)[0][0]) == 1


def test_vptq_chunked_assign_returns_true_squared_distance():
    """The residual must be `||x - c||^2`, not the expanded form without `||x||^2`."""

    generator = torch.Generator().manual_seed(17)
    data = torch.randn(37, 4, generator=generator)
    centroids = torch.randn(6, 4, generator=generator)

    assignment, residual = _chunked_assign(data, centroids)
    expected = ((data - centroids[assignment]) ** 2).sum(dim=1)
    assert torch.allclose(residual, expected, rtol=1e-6, atol=1e-6)
    # the k-means inertia depends on the absolute distance, not a per-row offset
    assert float(residual.min()) >= 0.0

    exact_assignment, exact_residual = _chunked_assign(centroids[:2], centroids)
    assert exact_assignment.tolist() == [0, 1]
    assert torch.allclose(exact_residual, torch.zeros(2), atol=1e-6)


def direct_assign_oracle(data, centroids):
    """Independent nearest centroid from direct float64 differences."""

    difference = data.to(torch.float64).unsqueeze(1) - centroids.to(
        torch.float64
    ).unsqueeze(0)
    distance = difference.square().sum(dim=2)
    return distance.argmin(dim=1), distance.min(dim=1).values


def direct_distance_oracle(row, centroids):
    """Full float64 squared distance from one row to every centroid."""

    difference = row.to(torch.float64).unsqueeze(0) - centroids.to(
        torch.float64
    )
    return difference.square().sum(dim=1)


def one_ulp_pair(vector_len, dtype):
    """The reported fixture: an exact match and its one-ULP neighbour."""

    exact = torch.ones(vector_len, dtype=dtype)
    neighbour = exact.clone()
    neighbour[0] = torch.nextafter(
        neighbour[0], torch.tensor(float("inf"), dtype=dtype)
    )
    return exact, neighbour


@pytest.mark.parametrize("vector_len", [8, 16, 32], ids=["len8", "len16", "len32"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_vptq_exact_centroid_beats_its_one_ulp_neighbour(vector_len, dtype):
    """An exact codebook entry must win against a neighbour one storage ULP away.

    The distance was scored as `||c||^2 - 2 x.c` in float32. Both terms are of
    the order of the row magnitude and they cancel, so the true gap between the
    exact entry and its neighbour rounded away and the neighbour won. Float64
    direct differences give the true distance, and they are the oracle here.
    """

    exact, neighbour = one_ulp_pair(vector_len, dtype)
    data = exact.float().unsqueeze(0)

    for codebook in (
        torch.stack([neighbour, exact]),
        torch.stack([exact, neighbour]),
    ):
        centroids = codebook.float()
        distances = direct_distance_oracle(data[0], centroids)
        # The fixture is a real non-tie: the exact entry has zero distance and
        # the neighbour is strictly farther away.
        assert float(distances.min()) == 0.0
        assert float(distances.max()) > 0.0
        expected_index = int(distances.argmin())
        assert float(distances[expected_index]) == 0.0
        assert torch.equal(centroids[expected_index], data[0])

        assignment, residual = _chunked_assign(data, centroids)
        assert int(assignment[0]) == expected_index
        assert float(residual[0]) == 0.0


@pytest.mark.parametrize("vector_len", [4, 16, 32], ids=["len4", "len16", "len32"])
def test_vptq_far_outlier_codebooks_keep_the_exact_match(vector_len):
    """A codebook spanning far outliers must not lose the exact entry.

    Mean-centring the screen removes the component shared by the row and its
    neighbours, but a codebook whose outliers are orders of magnitude larger
    still cancels: the reference point is pulled far away and the float32 score
    of the two close entries rounds to the same value. Only the direct pass can
    decide this row.
    """

    row = torch.ones(vector_len, dtype=torch.float16).float().unsqueeze(0)
    exact, neighbour = one_ulp_pair(vector_len, torch.float16)
    for far in (10.0, 1e3, 3e4, 6e4):
        for count in (1, 8, 512):
            far_rows = torch.full((count, vector_len), far, dtype=torch.float16)
            centroids = torch.cat(
                [neighbour.unsqueeze(0), exact.unsqueeze(0), far_rows]
            ).float()
            distances = direct_distance_oracle(row[0], centroids)
            assert int(distances.argmin()) == 1
            assert float(distances.min()) == 0.0

            assignment, residual = _chunked_assign(row, centroids)
            assert int(assignment[0]) == 1
            assert float(residual[0]) == 0.0


def test_vptq_assignment_separates_a_true_tie_from_a_one_ulp_offset():
    """Ties must pick the lowest index; a strictly nearer entry must not tie."""

    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    cases = {
        "tie01": torch.tensor([[0.5, 0.0]]),
        "tie12": torch.tensor([[1.5, 0.0]]),
        "tie23": torch.tensor([[2.5, 0.0]]),
        "below01": torch.tensor([[0.5 - 1e-7, 0.0]]),
        "above01": torch.tensor([[0.5 + 1e-7, 0.0]]),
        "exact0": torch.tensor([[0.0, 0.0]]),
        "exact3": torch.tensor([[3.0, 0.0]]),
    }

    import itertools

    for order in itertools.permutations(range(4)):
        codebook = centroids[list(order)]
        for name, row in cases.items():
            distances = direct_distance_oracle(row[0], codebook)
            expected_index = int(distances.argmin())
            assignment, residual = _chunked_assign(row, codebook)
            assert int(assignment[0]) == expected_index, (name, order)
            assert torch.allclose(
                residual.double(), distances.min(), rtol=1e-6, atol=1e-6
            ), (name, order)
            if name.startswith("exact"):
                # An exact entry has zero distance and cannot be beaten.
                assert float(residual[0]) == 0.0
            if name.startswith("tie"):
                # Equal distance keeps the lower codebook index: the first of the
                # two permuted positions that hold the tied entries.
                tied = distances == distances.min()
                assert int(tied.sum()) == 2, (name, order)
                assert int(assignment[0]) == int(tied.nonzero().min())


@pytest.mark.parametrize("chunk_rows", [1, 2, 3, 7])
def test_vptq_assignment_chunk_boundaries_keep_the_exact_match(chunk_rows):
    """Chunk boundaries must not change which entry wins.

    The chunk is expressed in bytes, so the same data is cut differently from
    the direct-pass row tile. Both shapes must reproduce the float64 oracle.
    """

    generator = torch.Generator().manual_seed(23)
    base = torch.randn(32, 8, generator=generator) * 0.02
    centroids = base.repeat_interleave(4, dim=0).contiguous()
    exact_rows = centroids[torch.randint(0, centroids.shape[0], (24,), generator=generator)]
    neighbour = torch.nextafter(
        centroids[:8], torch.full_like(centroids[:8], float("inf"))
    )
    data = torch.cat([exact_rows, neighbour, centroids[:8]])
    chunk_bytes = chunk_rows * centroids.shape[0] * data.element_size()

    expected_index, expected_distance = direct_assign_oracle(data, centroids)
    assignment, residual = _chunked_assign(data, centroids, chunk_bytes=chunk_bytes)
    assert torch.equal(assignment, expected_index)
    assert torch.allclose(
        residual.double(), expected_distance, rtol=1e-6, atol=1e-6
    )
    # Duplicated codebooks leave an exact match at distance zero.
    assert torch.all(residual >= 0)
    assert float(residual[:8].max()) == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vptq_weighted_kmeans_separates_a_one_ulp_pair(seed):
    """Two centres must represent two vectors that differ by one storage ULP.

    Both vectors were assigned to the same centre, so the training inertia could
    never reach zero even though a zero-error codebook exists.
    """

    first = torch.ones(16, dtype=torch.float16)
    second = first.clone()
    second[0] = torch.nextafter(
        second[0], torch.tensor(float("inf"), dtype=torch.float16)
    )
    data = torch.stack([first, second]).float()

    centroids, assignment = _weighted_kmeans(
        data, 2, None, iters=10, tol=0.0, seed=seed
    )
    reconstructed = centroids[assignment].double()
    sse = float((data.double() - reconstructed).square().sum())
    assert sse == 0.0
    assert sorted(int(index) for index in assignment.tolist()) == [0, 1]


@pytest.mark.parametrize("vector_len", [16, 32], ids=["len16", "len32"])
def test_vptq_quantize_column_stores_the_exact_index(vector_len):
    """The stored index and the packed column must agree with the distance.

    The reported defect was visible downstream: the wrong index was stored for a
    column that had an exact codebook match, and the reported residual did not
    show it.
    """

    exact, neighbour = one_ulp_pair(vector_len, torch.float16)
    column = torch.ones(vector_len, dtype=torch.float16).float()
    codebook = torch.stack([neighbour, exact]).float()
    qcfg = VPTQConfig(
        vector_lens=[-1, vector_len],
        num_centroids=[-1, 2],
        num_res_centroids=[-1, -1],
    )
    quantizer = VPTQ(
        module=torch.nn.Linear(vector_len, vector_len, bias=False), qcfg=qcfg
    )
    quantizer._outlier_size = 0
    quantizer._group_size = vector_len
    quantizer._group_num = 1

    assignment, _ = _chunked_assign(column.unsqueeze(0), codebook)
    assert int(assignment[0]) == 1

    quantized, index, res_index = quantizer._quantize_column(
        column.unsqueeze(1),
        0,
        group_bounds=[(0, 1)],
        vector_lens=[-1, vector_len],
        centroids={1: codebook},
        res_centroids={1: None},
    )
    assert index is not None
    assert index.flatten().tolist() == [1]
    assert res_index is None
    sse = float((column.double() - quantized.double().squeeze(1)).square().sum())
    assert sse == 0.0


@pytest.mark.parametrize(
    "shape",
    [(6,), (2, 6), (2, 3, 6), (2, 3, 5, 6)],
    ids=["rank1", "rank2", "rank3", "rank4"],
)
def test_vptq_quantizer_accumulates_calibration_hessian(shape):
    """`add_batch` must average `x^T x` over the calibration tokens."""

    qcfg = VPTQConfig(num_centroids=[-1, 16], num_res_centroids=[-1, -1], vector_lens=[-1, 4])
    quantizer = build_quantizer(torch.zeros(8, 6), qcfg)

    generator = torch.Generator().manual_seed(3)
    first = torch.randn(*shape, generator=generator, dtype=torch.float64)
    second = torch.randn(*shape, generator=generator, dtype=torch.float64)
    quantizer.add_batch(first)
    quantizer.add_batch(second)

    tokens = torch.cat([first.reshape(-1, 6), second.reshape(-1, 6)], dim=0)
    expected = (tokens.t() @ tokens) / tokens.shape[0]
    hessian = quantizer.materialize_hessian()
    normalized_error = float((hessian - expected).norm() / expected.norm())
    assert torch.isfinite(hessian).all()
    assert normalized_error <= 1e-6
    assert torch.allclose(hessian, expected, rtol=1e-12, atol=1e-12)
    assert quantizer.nsamples == tokens.shape[0]

    with pytest.raises(ValueError, match="at least one dimension"):
        quantizer.add_batch(torch.tensor(1.0))
    with pytest.raises(ValueError, match="expected 6 input features"):
        quantizer.add_batch(torch.randn(5))


def test_vptq_materialize_hessian_is_idempotent_and_accumulates_later_batches():
    """Repeated materialization must not erase the capture (#3869).

    `materialize_hessian` used to pop the per-device partials and clear the
    sample counts, so a second call returned zeros with `nsamples == 0` and a
    batch added after a materialization replaced the earlier statistics.
    """

    qcfg = VPTQConfig(num_centroids=[-1, 16], num_res_centroids=[-1, -1], vector_lens=[-1, 4])
    quantizer = build_quantizer(torch.zeros(8, 6), qcfg)

    generator = torch.Generator().manual_seed(11)
    # `add_batch` expects `[..., columns]`; H is the mean of `x^T x`.
    first = torch.randn(4, 6, generator=generator, dtype=torch.float64)
    second = torch.randn(3, 6, generator=generator, dtype=torch.float64)

    quantizer.add_batch(first)
    first_hessian = quantizer.materialize_hessian()
    first_samples = quantizer.nsamples
    expected_first = (first.t() @ first) / first.shape[0]
    torch.testing.assert_close(first_hessian, expected_first, rtol=1e-12, atol=1e-12)
    assert first_samples == first.shape[0]

    repeated = quantizer.materialize_hessian()
    torch.testing.assert_close(repeated, first_hessian, rtol=0.0, atol=0.0)
    assert quantizer.nsamples == first_samples

    quantizer.add_batch(second)
    merged = quantizer.materialize_hessian()
    tokens = torch.cat([first, second], dim=0)
    expected_merged = (tokens.t() @ tokens) / tokens.shape[0]
    torch.testing.assert_close(merged, expected_merged, rtol=1e-12, atol=1e-12)
    assert quantizer.nsamples == tokens.shape[0]

    # A third call with no new batches still returns the merged statistics.
    torch.testing.assert_close(quantizer.materialize_hessian(), merged, rtol=0.0, atol=0.0)
    assert quantizer.nsamples == tokens.shape[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA/HIP device")
def test_vptq_repeat_materialization_honours_a_changed_target_device():
    """A cached Hessian must move to an explicitly requested device (#3916).

    Inspecting on CPU and then quantizing on GPU used to return the CPU tensor
    from the repeat-materialization fast path, so the GPU pass received host
    data. The cached statistics themselves must stay untouched.
    """

    qcfg = VPTQConfig(num_centroids=[-1, 16], num_res_centroids=[-1, -1], vector_lens=[-1, 4])
    quantizer = build_quantizer(torch.zeros(8, 6), qcfg)

    generator = torch.Generator().manual_seed(17)
    rows = torch.randn(4, 6, generator=generator, dtype=torch.float64)
    quantizer.add_batch(rows)

    cpu_hessian = quantizer.materialize_hessian(torch.device("cpu"))
    samples = quantizer.nsamples
    assert cpu_hessian.device.type == "cpu"

    gpu_hessian = quantizer.materialize_hessian(torch.device("cuda:0"))
    assert gpu_hessian.device.type == "cuda"
    assert quantizer.nsamples == samples
    torch.testing.assert_close(gpu_hessian.cpu(), cpu_hessian, rtol=0.0, atol=0.0)

    # The cached statistics stay on their original device and are still correct.
    again = quantizer.materialize_hessian(torch.device("cpu"))
    assert again.device.type == "cpu"
    torch.testing.assert_close(again, cpu_hessian, rtol=0.0, atol=0.0)
    assert quantizer.nsamples == samples

    # A same-device request still returns the cached tensor itself.
    assert quantizer.materialize_hessian(torch.device("cpu")) is again


def test_vptq_hessian_reduction_uses_the_direction_aware_move(monkeypatch):
    """The per-device partial merge must not issue a raw cross-device copy.

    Partials are keyed by the device that captured them, so the merge can move
    a tensor between accelerators. On an asymmetric ROCm peer topology that
    direct copy segfaults inside ``hipMemcpyPeerAsync``, so the merge goes
    through ``safe_move_to`` even for a plain dtype cast.
    """

    qcfg = VPTQConfig(num_centroids=[-1, 16], num_res_centroids=[-1, -1], vector_lens=[-1, 4])
    quantizer = build_quantizer(torch.zeros(8, 6), qcfg)

    # A float32 partial forces the cast branch; the real device move is covered
    # by the P2P tests.
    partial = torch.full((6, 6), 8.0, dtype=torch.float32)
    quantizer._device_hessian_partials[torch.device("cpu")] = partial
    quantizer._device_sample_counts[torch.device("cpu")] = 4
    quantizer.nsamples = 4

    calls = []

    def fake_move(tensor, device, *, dtype=None, **kwargs):
        calls.append((tensor.dtype, torch.device(device), dtype))
        return tensor.to(dtype=dtype)

    monkeypatch.setattr(vptq_module, "safe_move_to", fake_move)

    hessian = quantizer.materialize_hessian(torch.device("cpu"))

    assert calls == [(torch.float32, torch.device("cpu"), torch.float64)]
    assert torch.allclose(hessian, torch.full((6, 6), 2.0, dtype=torch.float64))


def test_vptq_percdamp_is_applied_exactly_once():
    """`percdamp` must be the only damping: `U^T U == (H + percdamp * I)^-1`."""

    raw = torch.diag(torch.linspace(0.5, 4.0, 32, dtype=torch.float64))
    # `quantize_weight` normalizes the Hessian to mean diagonal 1 before the pass
    normalized = raw / raw.diagonal().mean()
    identity = torch.eye(32, dtype=torch.float64)

    inverses = {}
    for percdamp in (0.0, 0.01, 0.25):
        qcfg = VPTQConfig(
            vector_lens=[-1, 4],
            num_centroids=[-1, 16],
            num_res_centroids=[-1, -1],
            kmeans_iters=2,
            percdamp=percdamp,
        )
        quantizer = build_quantizer(torch.zeros(16, 32), qcfg)
        upper = quantizer._inverse_hessian_cholesky(normalized.clone())
        inverse = upper.t().double() @ upper.double()
        oracle = torch.linalg.inv(normalized + percdamp * identity)

        # a float64 oracle keeps this far below the 1e-6 matrix tolerance
        assert torch.allclose(inverse, oracle, rtol=1e-9, atol=1e-9), (
            f"percdamp={percdamp}: max drift {float((inverse - oracle).abs().max())}"
        )
        inverses[percdamp] = inverse

    # percdamp=0 applies no damping at all, and nonzero values change the matrix
    assert torch.allclose(inverses[0.0], torch.linalg.inv(normalized), rtol=1e-9, atol=1e-9)
    assert not torch.allclose(inverses[0.0], inverses[0.01])
    assert not torch.allclose(inverses[0.01], inverses[0.25])


class _ScalarReadRecorder(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        self.scalar_reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.scalar_reads += 1
        return func(*args, **(kwargs or {}))


def test_vptq_inverse_hessian_damping_has_no_host_scalar_read():
    """Damping must stay on-device so each module's pass does not serialize."""

    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        kmeans_iters=2,
        percdamp=0.01,
    )
    quantizer = build_quantizer(torch.zeros(16, 32), qcfg)
    hessian = torch.diag(torch.linspace(0.5, 4.0, 32, dtype=torch.float64))

    recorder = _ScalarReadRecorder()
    with recorder:
        upper = quantizer._inverse_hessian_cholesky(hessian)

    assert recorder.scalar_reads == 0
    assert torch.isfinite(upper).all()


def test_vptq_percdamp_reaches_the_error_propagation_pass():
    """Changing `percdamp` must change the quantized weight, not just a helper."""

    generator = torch.Generator().manual_seed(25)
    weight = torch.randn(24, 32, generator=generator) * 0.05
    # correlated features: the Hessian stays positive definite but the
    # inverse used by the pass is sensitive to the requested damping
    features = torch.randn(32, 32, generator=generator)
    hessian = features.t() @ features
    hessian = (hessian / hessian.diagonal().mean()).double()

    quantized = {}
    for percdamp in (0.0, 0.9):
        qcfg = VPTQConfig(
            vector_lens=[-1, 4],
            num_centroids=[-1, 64],
            num_res_centroids=[-1, -1],
            kmeans_iters=8,
            percdamp=percdamp,
        )
        quantizer = build_quantizer(weight, qcfg)
        # the synthetic Hessian stands in for the calibration Hessian, so the
        # sample-count fallback must not replace it with the identity
        quantizer.fallback = None
        result, _loss = quantizer.quantize_weight(weight, hessian)
        quantized[percdamp] = result.quantized_weight

    assert not torch.allclose(quantized[0.0], quantized[0.9])


def test_vptq_rejects_convolution_modules():
    """The dense-weight runtime cannot preserve convolutional semantics."""

    qcfg = VPTQConfig(vector_lens=[-1, 4], num_centroids=[-1, 16], kmeans_iters=2)
    for layer in (
        torch.nn.Conv1d(8, 6, kernel_size=3, bias=False),
        torch.nn.Conv2d(4, 6, kernel_size=3, bias=False),
    ):
        with pytest.raises(ValueError, match="nn.Linear.*transformers.Conv1D"):
            VPTQ(module=layer, qcfg=qcfg)


def test_vptq_transformers_conv1d_roundtrip():
    """`transformers.Conv1D` stores `(in, out)` and must transpose into the runtime."""

    torch.manual_seed(26)
    conv1d = transformers.Conv1D(16, 32)  # (nf, nx) = (out_features, in_features)
    conv1d.weight.data.copy_(torch.randn(32, 16) * 0.05)
    conv1d.bias.data.copy_(torch.randn(16) * 0.05)

    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 64],
        num_res_centroids=[-1, -1],
        kmeans_iters=8,
    )
    quantizer = VPTQ(module=conv1d, qcfg=qcfg)
    activations = torch.randn(2, 7, 32)
    quantizer.add_batch(activations)
    result, _duration, _loss = quantizer.quantize()

    module = build_module(qcfg, 32, 16, bias=True)
    module.pack(linear=conv1d, vptq_result=result)

    dequantized = module.dequantize()
    assert dequantized.shape == conv1d.weight.t().shape
    assert torch.equal(dequantized, result.quantized_weight)
    assert torch.equal(dequantized.float(), oracle_reconstruct(result, module))

    actual = module(activations)
    expected = conv1d(activations)
    assert actual.shape == expected.shape
    # a transposed or otherwise mis-shaped reconstruction would not stay close
    relative_error = (actual - expected).detach().norm() / expected.detach().norm()
    assert float(relative_error) < 0.5


@pytest.mark.parametrize("layout_kind", ["owned", "external"])
def test_vptq_owned_and_structural_conv1d_roundtrip(layout_kind):
    """Owned and structurally compatible Conv1D modules share the round trip."""

    import torch.nn as nn

    from gptqmodel_torch.conv1d import Conv1D as OwnedConv1D

    class Conv1D(nn.Module):
        def __init__(self, nf, nx):
            super().__init__()
            self.nf = nf
            self.nx = nx
            self.weight = nn.Parameter(torch.empty(nx, nf))
            self.bias = nn.Parameter(torch.zeros(nf))

        def forward(self, x):
            return torch.addmm(
                self.bias,
                x.reshape(-1, x.shape[-1]),
                self.weight,
            ).reshape(*x.shape[:-1], self.nf)

    torch.manual_seed(31)
    if layout_kind == "owned":
        conv1d = OwnedConv1D(16, 32)
    else:
        conv1d = Conv1D(16, 32)
    with torch.no_grad():
        conv1d.weight.copy_(torch.randn(32, 16) * 0.05)
        conv1d.bias.copy_(torch.randn(16) * 0.05)

    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 64],
        num_res_centroids=[-1, -1],
        kmeans_iters=8,
    )
    quantizer = VPTQ(module=conv1d, qcfg=qcfg)
    activations = torch.randn(2, 7, 32)
    quantizer.add_batch(activations)
    result, _duration, _loss = quantizer.quantize()

    module = build_module(qcfg, 32, 16, bias=True)
    module.pack(linear=conv1d, vptq_result=result)

    dequantized = module.dequantize()
    assert dequantized.shape == (16, 32)
    assert torch.equal(dequantized, result.quantized_weight)
    actual = module(activations)
    expected = conv1d(activations)
    relative_error = (actual - expected).detach().norm() / expected.detach().norm()
    assert float(relative_error) < 0.5


def test_vptq_rejects_malformed_structural_conv1d():
    import torch.nn as nn

    class Conv1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.nf = 7
            self.weight = nn.Parameter(torch.randn(16, 8))

    qcfg = VPTQConfig(vector_lens=[-1, 4], num_centroids=[-1, 16], kmeans_iters=2)
    with pytest.raises(ValueError, match="nn.Linear.*transformers.Conv1D"):
        VPTQ(module=Conv1D(), qcfg=qcfg)


def test_vptq_linear_applies_lora_adapter():
    """A loaded LoRA adapter must be added to the dequantized linear output."""

    torch.manual_seed(28)
    weight, hessian = synthetic_problem(out_features=16, in_features=32, seed=27)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        kmeans_iters=4,
    )
    quantizer = build_quantizer(weight, qcfg)
    result, _loss = quantizer.quantize_weight(weight, hessian)

    lora = Lora(
        rank=1,
        # merged-weight layout: (in_features, rank) x (rank, out_features)
        lora_A=torch.randn(32, 1) * 0.1,
        lora_B=torch.randn(1, 16) * 0.1,
    )
    module = build_module(qcfg, 32, 16, adapter=lora)
    module.pack(linear=quantizer.layer, vptq_result=result)

    for activations in (torch.randn(3, 32), torch.randn(2, 5, 32)):
        base = torch.nn.functional.linear(activations, module.dequantize())
        delta = (activations @ module.adapter.lora_A) @ module.adapter.lora_B
        actual = module(activations)
        assert not torch.allclose(actual, base)
        assert torch.allclose(actual, base + delta, atol=1e-6)


# ---------------------------------------------------------------------------
# inference kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_vptq_inference_matches_torch_oracle(dtype):
    """The kernel must preserve the activation dtype and match a dense oracle."""

    weight, hessian = synthetic_problem(out_features=48, in_features=64)
    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 4],
        kmeans_iters=12,
        enable_norm=True,
        enable_perm=True,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    result, _ = quantizer.quantize_weight(weight, hessian, target_dtype=dtype)

    module = build_module(qcfg, weight.shape[1], weight.shape[0], dtype=dtype)
    module.pack(linear=quantizer.layer, vptq_result=result)
    # One activation dtype per module (contracts/kernel/forward-dtype.md):
    # the FP32 arithmetic check below uses its own copy.
    fp32_module = copy.deepcopy(module)

    generator = torch.Generator().manual_seed(7)
    activations = torch.randn(5, 64, generator=generator).to(dtype)
    actual = module(activations)
    assert actual.dtype == dtype

    # visible-output comparison: oracle rounded to the same dtype
    oracle_weight = oracle_reconstruct(result, module).to(torch.float64)
    oracle = (activations.to(torch.float64) @ oracle_weight.t()).to(dtype)
    drift = (actual.to(torch.float64) - oracle.to(torch.float64)).abs()
    assert float(drift.max()) <= 2e-3

    # fp32 arithmetic comparison, separate from the mandatory output rounding
    fp32_actual = fp32_module(activations.to(torch.float32))
    assert fp32_actual.dtype == torch.float32
    fp32_oracle = activations.to(torch.float64) @ oracle_weight.t()
    fp32_drift = (fp32_actual.to(torch.float64) - fp32_oracle).abs()
    assert float(fp32_drift.max()) <= 1e-5


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_cuda_quantize_and_infer(dtype):
    """Quantization and inference must run on the target accelerator."""

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA is required for VPTQ accelerator coverage (VPTQ_CUDA is CUDA-only)")

    device = torch.device("cuda:0")
    weight, hessian = synthetic_problem(out_features=64, in_features=128)
    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 4],
        kmeans_iters=12,
        enable_norm=True,
        enable_perm=True,
    )

    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    quantizer.layer.to(device)
    result, loss = quantizer.quantize_weight(
        weight.to(device=device, dtype=dtype), hessian.to(device), target_dtype=dtype
    )
    assert math.isfinite(loss)
    assert result.indices[1].device.type == "cuda"

    module = build_module(
        qcfg, weight.shape[1], weight.shape[0], dtype=dtype, linear_cls=VPTQCudaLinear
    ).to(device)
    module.pack(linear=quantizer.layer, vptq_result=result)
    assert module.centroids.weight.device == device

    dequantized = module.dequantize()
    assert dequantized.device == device
    assert torch.equal(dequantized.cpu(), result.quantized_weight.cpu())
    assert torch.equal(dequantized.cpu().float(), oracle_reconstruct(result, module).cpu())

    generator = torch.Generator().manual_seed(11)
    activations = torch.randn(4, weight.shape[1], generator=generator).to(device=device, dtype=dtype)
    actual = module(activations)
    assert actual.dtype == dtype and actual.device == device

    oracle_weight = oracle_reconstruct(result, module).to(device=device, dtype=torch.float64)
    oracle = (activations.to(torch.float64) @ oracle_weight.t()).to(dtype)
    assert float((actual.to(torch.float64) - oracle.to(torch.float64)).abs().max()) <= 2e-3


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vector_len", [4, 8, 16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8, 16, 17, 64, 127, 128, 129, 1024, 2048])
def test_vptq_cuda_linear_matches_independent_torch_oracle(dtype, rows, vector_len, monkeypatch):
    """Check fused and dense CUDA dispatch around the M crossover against an oracle."""

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA is required for VPTQ fused inference coverage (VPTQ_CUDA is CUDA-only)")

    device = torch.device("cuda:0")
    weight, hessian = synthetic_problem(out_features=64, in_features=128, seed=71)
    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, vector_len],
        kmeans_iters=12,
        enable_norm=True,
        enable_perm=True,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    result, _ = quantizer.quantize_weight(
        weight.to(device=device, dtype=dtype), hessian.to(device), target_dtype=dtype
    )
    module = build_module(
        qcfg, weight.shape[1], weight.shape[0], dtype=dtype, linear_cls=VPTQCudaLinear
    ).to(device)
    module.pack(linear=quantizer.layer, vptq_result=result)

    from gptqmodel.utils.vptq_cuda import (
        vptq_cuda_dequantize as real_vptq_cuda_dequantize,
    )
    from gptqmodel.utils.vptq_cuda import (
        vptq_cuda_linear as real_vptq_cuda_linear,
    )

    fused_calls = []
    dequantized_weights = []

    def record_fused_call(*args, **kwargs):
        fused_calls.append(True)
        return real_vptq_cuda_linear(*args, **kwargs)

    def record_dequantize(*args, **kwargs):
        weight = real_vptq_cuda_dequantize(*args, **kwargs)
        dequantized_weights.append(weight)
        return weight

    monkeypatch.setattr("gptqmodel.utils.vptq_cuda.vptq_cuda_linear", record_fused_call)
    monkeypatch.setattr("gptqmodel.utils.vptq_cuda.vptq_cuda_dequantize", record_dequantize)

    generator = torch.Generator().manual_seed(73)
    activations = torch.randn(rows, 128, generator=generator, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    actual = module(activations)
    assert actual.dtype == dtype
    fused_expected = rows <= _vptq_cuda_fused_max_rows(module)
    assert bool(fused_calls) is fused_expected
    assert bool(dequantized_weights) is not fused_expected

    oracle_weight = oracle_reconstruct(result, module).to(device=device)
    oracle_raw = activations.to(torch.float64) @ oracle_weight.to(torch.float64).t()
    oracle_rounded = oracle_raw.to(dtype)
    # Both dispatches use an independently reconstructed FP64 oracle. A few
    # BF16 outputs can straddle a rounding midpoint after FP32 accumulation.
    # Adjudicate only adjacent codes at proven midpoints, never widen tolerance.
    close = (actual.float() - oracle_rounded.float()).abs() <= 2e-3 + 2e-3 * oracle_rounded.float().abs()
    if not close.all():
        got, want = actual[~close], oracle_rounded[~close]
        assert torch.equal(torch.nextafter(got, want), want)
        midpoint = (got.double() + want.double()) / 2
        distance = (oracle_raw[~close] - midpoint).abs()
        assert (distance <= 1e-6).all(), distance.max().item()
        print("adjudicated output rounding ties", distance.numel(), "max midpoint distance", distance.max().item())
    torch.testing.assert_close(actual.float()[close], oracle_rounded.float()[close], rtol=2e-3, atol=2e-3)



@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 3, 4])
def test_vptq_cuda_outlier_path_matches_independent_torch_oracle(dtype, rows):
    """Both native CUDA paths handle outliers, groups, residuals, permutation and norm."""

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA is required for VPTQ CUDA outlier coverage (VPTQ_CUDA is CUDA-only)")

    device = torch.device("cuda:0")
    weight, hessian = synthetic_problem(out_features=32, in_features=64, seed=83)
    qcfg = VPTQConfig(
        num_centroids=[8, 16],
        num_res_centroids=[-1, 4],
        vector_lens=[4, 4],
        npercent=12.5,
        group_num=2,
        kmeans_iters=8,
        enable_norm=True,
        enable_perm=True,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    result, _ = quantizer.quantize_weight(
        weight.to(device=device, dtype=dtype), hessian.to(device), target_dtype=dtype
    )
    module = build_module(
        qcfg, weight.shape[1], weight.shape[0], dtype=dtype, linear_cls=VPTQCudaLinear
    ).to(device)
    module.pack(linear=quantizer.layer, vptq_result=result)

    activations = torch.randn(rows, weight.shape[1], device=device, dtype=dtype)
    actual = module(activations)
    oracle_weight = oracle_reconstruct(result, module).to(device=device)
    oracle = torch.nn.functional.linear(activations, oracle_weight.to(dtype=dtype))
    assert actual.dtype == dtype
    assert float((actual.float() - oracle.float()).abs().max()) <= 2e-3


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(0, 128), (2, 0, 128)])
def test_vptq_cuda_empty_rows_skip_kernel_and_preserve_adapter(shape, monkeypatch):
    """Empty CUDA inputs preserve Linear shape and adapter behavior without a launch."""

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA is required for VPTQ empty-input coverage (VPTQ_CUDA is CUDA-only)")

    class AddOneAdapter:
        def apply(self, *, x, out):
            return out + 1

    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 4],
        kmeans_iters=12,
        enable_norm=True,
        enable_perm=True,
    )
    module = build_module(
        qcfg, 128, 64, dtype=torch.float16, linear_cls=VPTQCudaLinear
    ).to("cuda")
    # VPTQ currently rejects adapters during normal backend selection, but its
    # forward path still preserves an attached adapter for shared linear APIs.
    module.adapter = AddOneAdapter()

    def fail_if_kernel_called(*args, **kwargs):
        raise AssertionError("empty input must not dispatch the CUDA kernel")

    monkeypatch.setattr("gptqmodel.utils.vptq_cuda.vptq_cuda_linear", fail_if_kernel_called)
    x = torch.empty(shape, device="cuda", dtype=torch.float16)
    actual = module(x)
    assert actual.shape == shape[:-1] + (64,)
    assert actual.dtype == x.dtype and actual.device == x.device
    assert torch.equal(actual, torch.ones_like(actual))


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------
def test_vptq_processor_participates_in_calibration_coverage_policy():
    """Never-invoked VPTQ modules must be pruned or reported, never quantized blind."""

    from gptqmodel.looper.stage_subset import _resolve_subset_calibration_coverage_policy
    from gptqmodel.looper.vptq_processor import VPTQProcessor

    policy = _resolve_subset_calibration_coverage_policy(object.__new__(VPTQProcessor), None)
    assert policy.validate_input_coverage is True
    assert policy.prune_uncovered_modules is True
    assert policy.record_dynamic_exclusions is True


_CALIBRATION_TEXTS = [
    "tiny vptq calibration sample one with enough tokens to survive minimum length filtering",
    "tiny vptq calibration sample two with repeated words to exercise the vector quantization path",
    "another synthetic calibration example that is intentionally verbose so filtering does not remove it",
] * 2


def _build_local_tokenizer(model_dir: Path) -> PreTrainedTokenizerFast:
    """Persist a minimal tokenizer because the GPT-QModel load path expects local files."""

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        _CALIBRATION_TEXTS,
        WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(model_dir)
    return fast_tokenizer


def _build_tiny_qwen3_fixture(model_dir: Path):
    """Save a tiny dense HF checkpoint that still exercises the real qwen3 path."""

    config = Qwen3Config(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen3ForCausalLM(config).save_pretrained(model_dir)
    return config, _build_local_tokenizer(model_dir)


def _build_tiny_gpt2_fixture(model_dir: Path):
    """Save a tiny GPT-2 checkpoint whose projections are `transformers.Conv1D`."""

    config = GPT2Config(
        n_layer=1,
        n_embd=32,
        n_head=4,
        n_positions=32,
        n_ctx=32,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    GPT2LMHeadModel(config).save_pretrained(model_dir)
    return config, _build_local_tokenizer(model_dir)


def _build_calibration_dataset(tokenizer: PreTrainedTokenizerFast):
    return [
        {
            "input_ids": tokenizer(text, return_tensors="pt")["input_ids"],
            "attention_mask": tokenizer(text, return_tensors="pt")["attention_mask"],
        }
        for text in _CALIBRATION_TEXTS
    ]


@pytest.mark.cpu
@pytest.mark.slow
def test_tiny_qwen3_vptq_quantization_smoke(tmp_path: Path):
    """Quantize, save and reload a tiny model, then compare greedy decoding."""

    native_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    native_dir.mkdir()

    _, tokenizer = _build_tiny_qwen3_fixture(native_dir)
    calibration = _build_calibration_dataset(tokenizer)

    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 8],
        kmeans_iters=8,
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(native_dir), quantization=qcfg, backend=BACKEND.VPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.VPTQ_TORCH)

    expected_modules = [
        f"model.model.layers.0.self_attn.{projection}"
        for projection in ("q", "k", "v", "out")
    ] + [
        f"model.model.layers.0.mlp.{projection}" for projection in ("gate", "up", "down")
    ]
    for name in expected_modules:
        module = dict(model.named_modules())[name]
        assert isinstance(module, VPTQLinear), name

    # each quantized layer must reproduce its own dequantized weight exactly
    for name in expected_modules:
        module = dict(model.named_modules())[name]
        activations = torch.randn(2, module.in_features, dtype=torch.float32)
        assert torch.allclose(
            module(activations),
            activations @ module.dequantize().float().t(),
            atol=1e-5,
            rtol=1e-5,
        )

    prompt = "tiny vptq calibration sample"
    inputs = tokenizer(prompt, return_tensors="pt")
    model.save(quantized_dir)

    reloaded = GPTQModel.load(str(quantized_dir), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert reloaded.quantize_config.method == METHOD.VPTQ
    assert reloaded.quantize_config.format == FORMAT.VPTQ
    assert reloaded.quantize_config.bits == qcfg.bits
    assert reloaded.quantize_config.num_centroids == qcfg.num_centroids
    assert reloaded.quantize_config.vector_lens == qcfg.vector_lens

    reloaded_modules = dict(reloaded.named_modules())
    for name in expected_modules:
        assert isinstance(reloaded_modules[name], VPTQLinear), name
        assert torch.equal(reloaded_modules[name].dequantize(), dict(model.named_modules())[name].dequantize())

    # the packed checkpoint must compute what dense inference with the
    # reconstructed weights computes
    with torch.no_grad():
        packed_logits = reloaded.model(**inputs).logits
        packed_tokens = reloaded.model.generate(**inputs, max_new_tokens=4, do_sample=False)
    assert torch.isfinite(packed_logits).all()

    for name in expected_modules:
        module = reloaded_modules[name]
        # `reloaded.named_modules()` is rooted at the GPT-QModel wrapper
        parent_path, attribute = name[len("model."):].rsplit(".", 1)
        dense = torch.nn.Linear(
            module.in_features, module.out_features, bias=False, dtype=module.codebook_dtype
        )
        dense.weight.data.copy_(module.dequantize())
        setattr(reloaded.model.get_submodule(parent_path), attribute, dense)

    with torch.no_grad():
        dense_logits = reloaded.model(**inputs).logits
        dense_tokens = reloaded.model.generate(**inputs, max_new_tokens=4, do_sample=False)

    assert torch.allclose(packed_logits, dense_logits, atol=2e-3, rtol=2e-3)
    assert torch.equal(packed_tokens, dense_tokens)
    assert packed_tokens.shape[-1] == inputs["input_ids"].shape[-1] + 4


@pytest.mark.cpu
@pytest.mark.slow
def test_tiny_gpt2_vptq_conv1d_quantize_save_reload(tmp_path: Path):
    """Processor replay and feature inference must preserve Conv1D orientation."""

    native_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    native_dir.mkdir()

    _, tokenizer = _build_tiny_gpt2_fixture(native_dir)
    calibration = _build_calibration_dataset(tokenizer)

    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 8],
        kmeans_iters=8,
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(native_dir), quantization=qcfg, backend=BACKEND.VPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.VPTQ_TORCH)

    expected_modules = {
        "model.transformer.h.0.self_attn.fused_qkv": (32, 96),
        "model.transformer.h.0.self_attn.out": (32, 32),
        "model.transformer.h.0.mlp.up": (32, 128),
        "model.transformer.h.0.mlp.down": (128, 32),
    }
    wide_bias_name = "model.transformer.h.0.self_attn.fused_qkv"
    wide_bias_module = dict(model.named_modules())[wide_bias_name]
    assert wide_bias_module.bias is not None
    wide_bias_module.bias.data[0] = -65537.0

    for name, (in_features, out_features) in expected_modules.items():
        module = dict(model.named_modules())[name]
        assert isinstance(module, VPTQLinear), name
        assert (module.in_features, module.out_features) == (in_features, out_features)
        assert module.dequantize().shape == (out_features, in_features)
        activations = torch.randn(2, 3, in_features)
        assert module(activations).shape == (2, 3, out_features)

    prompt = "tiny vptq calibration sample"
    inputs = tokenizer(prompt, return_tensors="pt")
    model.save(quantized_dir)

    for load_dtype in (torch.float16, torch.bfloat16):
        reloaded = GPTQModel.load(str(quantized_dir), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=load_dtype))
        restored_bias = dict(reloaded.named_modules())[wide_bias_name].bias
        assert restored_bias.dtype is torch.float32
        assert restored_bias[0].item() == -65537.0
    reloaded_modules = dict(reloaded.named_modules())
    for name, (in_features, out_features) in expected_modules.items():
        restored = reloaded_modules[name]
        assert isinstance(restored, VPTQLinear), name
        assert (restored.in_features, restored.out_features) == (in_features, out_features)
        assert restored.dequantize().shape == (out_features, in_features)
        assert torch.equal(restored.dequantize(), dict(model.named_modules())[name].dequantize())

    with torch.no_grad():
        logits = reloaded.model(**inputs).logits
        tokens = reloaded.model.generate(**inputs, max_new_tokens=2, do_sample=False)
    assert torch.isfinite(logits).all()
    assert tokens.shape[-1] == inputs["input_ids"].shape[-1] + 2


@pytest.mark.cpu
@pytest.mark.slow
def test_tiny_qwen3_vptq_grouped_checkpoint_roundtrip(tmp_path: Path):
    """A grouped layout with a partial last group must survive save and reload."""

    native_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    native_dir.mkdir()
    _, tokenizer = _build_tiny_qwen3_fixture(native_dir)
    calibration = _build_calibration_dataset(tokenizer)

    # 64 hidden and 128 intermediate channels over groups of 12 leave 8 and 4
    # padding channels in the last group
    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 8],
        group_size=12,
        kmeans_iters=8,
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(native_dir), quantization=qcfg, backend=BACKEND.VPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.VPTQ_TORCH)

    grouped = {
        name: module for name, module in model.named_modules() if isinstance(module, VPTQLinear)
    }
    assert grouped
    for module in grouped.values():
        assert module.group_size == 12
        assert module.group_num * module.group_size >= module.in_features
        assert module.dequantize().shape == (module.out_features, module.in_features)

    model.save(quantized_dir)
    reloaded = GPTQModel.load(str(quantized_dir), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert reloaded.quantize_config.group_size == 12

    reloaded_modules = dict(reloaded.named_modules())
    for name, module in grouped.items():
        restored = reloaded_modules[name]
        assert isinstance(restored, VPTQLinear)
        assert restored.group_size == module.group_size
        assert restored.group_num == module.group_num
        assert torch.equal(
            restored.dequantize().float(), module.dequantize().float()
        ), name

    inputs = tokenizer("tiny vptq calibration sample", return_tensors="pt")
    with torch.no_grad():
        logits = reloaded.model(**inputs).logits
    assert torch.isfinite(logits).all()


@pytest.mark.cuda
@pytest.mark.slow
def test_tiny_qwen3_vptq_cuda_smoke(tmp_path: Path):
    """Run the real calibration/quantize/pack lifecycle on an accelerator."""

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA is required for the VPTQ accelerator smoke test (VPTQ_CUDA is CUDA-only)")

    native_dir = tmp_path / "native"
    native_dir.mkdir()
    _, tokenizer = _build_tiny_qwen3_fixture(native_dir)
    calibration = _build_calibration_dataset(tokenizer)

    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 8],
        kmeans_iters=8,
        placement=PlacementConfig(device="cuda:0"),
    )
    model = GPTQModel.load(
        str(native_dir),
        quantization=qcfg,
        backend=BACKEND.VPTQ_TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.VPTQ_TORCH)

    module = dict(model.named_modules())["model.model.layers.0.self_attn.q"]
    assert isinstance(module, VPTQLinear)
    # packed modules are created on CPU and moved to the accelerator afterwards
    module = module.to("cuda")
    assert module.centroids.weight.device.type == "cuda"

    dense = module.dequantize()
    activations = torch.randn(2, module.in_features, dtype=torch.bfloat16, device=dense.device)
    output = module(activations)
    # The model runs in BF16, so the module serves BF16 only
    # (contracts/kernel/forward-dtype.md); compare against the BF16-rounded oracle.
    assert output.dtype == torch.bfloat16
    assert torch.allclose(
        output.float(),
        (activations.float() @ dense.float().t()).to(torch.bfloat16).float(),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.cuda
@pytest.mark.slow
def test_tiny_qwen3_vptq_cuda_auto_reload_uses_the_native_kernel(tmp_path: Path):
    """An AUTO reload of a saved checkpoint must run the fused CUDA kernel.

    The end-to-end assertion the tie missed: the checkpoint round trip under
    AUTO has to load ``VPTQCudaLinear`` modules, and greedy decode must stay
    label-identical to the portable kernel on the same checkpoint.
    """

    from gptqmodel.utils import importer

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA is required for VPTQ AUTO reload coverage (VPTQ_CUDA is CUDA-only)")

    VPTQCudaLinear.cached_validate_once.cache_clear()
    importer.clear_validation_cache()
    try:
        ok, error = VPTQCudaLinear.cached_validate_once()
        if not ok:
            pytest.skip(f"VPTQ_CUDA is unavailable on this host: {error}")
    finally:
        VPTQCudaLinear.cached_validate_once.cache_clear()

    native_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    native_dir.mkdir()
    _, tokenizer = _build_tiny_qwen3_fixture(native_dir)
    calibration = _build_calibration_dataset(tokenizer)

    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 8],
        kmeans_iters=8,
    )
    model = GPTQModel.load(str(native_dir), quantization=qcfg, backend=BACKEND.VPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.VPTQ_TORCH)
    model.save(quantized_dir)

    importer.clear_validation_cache()
    try:
        auto_model = GPTQModel.load(str(quantized_dir), backend=BACKEND.AUTO, dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cuda:0"))
        auto_modules = [
            (name, module) for name, module in auto_model.named_modules() if isinstance(module, VPTQLinear)
        ]
        assert auto_modules, "the AUTO reload produced no VPTQ layers"
        for name, module in auto_modules:
            assert isinstance(module, VPTQCudaLinear), (name, type(module).__name__)

        inputs = tokenizer("tiny vptq calibration sample", return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            auto_tokens = auto_model.model.generate(**inputs, max_new_tokens=4, do_sample=False)
        del auto_model
        torch.cuda.empty_cache()

        reference = GPTQModel.load(
            str(quantized_dir), backend=BACKEND.VPTQ_TORCH, dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cuda:0")
        )
        with torch.no_grad():
            reference_tokens = reference.model.generate(**inputs, max_new_tokens=4, do_sample=False)
    finally:
        importer.clear_validation_cache()

    assert torch.equal(auto_tokens, reference_tokens)


def test_vptq_pack_preserves_fp32_bias_range():
    """A loaded FP32 bias must survive packing and cancel a wide FP16 dot.

    The quantizer path copies the source layer's bias into the module's buffer.
    Narrowing that buffer to the codebook dtype would turn an FP32 ``-65536``
    bias into FP16 ``-inf`` before forward dispatch even runs.
    """

    weight = torch.ones((1, 16), dtype=torch.float32)
    hessian = torch.eye(16, dtype=torch.float32)
    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        kmeans_iters=4,
    )
    source = torch.nn.Linear(16, 1, bias=True, dtype=torch.float32)
    source.weight.data.copy_(weight)
    source.bias.data.fill_(-65536.0)
    quantizer = VPTQ(module=source, qcfg=qcfg)
    quantizer.fallback = None
    result, _loss = quantizer.quantize_weight(weight, hessian)

    for dtype in (torch.float16, torch.bfloat16):
        module = build_module(qcfg, 16, 1, dtype=dtype, bias=True)
        module.pack(linear=source, vptq_result=result)

        assert module.bias.dtype is torch.float32
        assert float(module.bias.item()) == -65536.0

        # The encoded weight is one E2M1-style code with a unit scale, so
        # sixteen FP16 4096 activations exceed the FP16 finite range.
        x = torch.full((1, 16), 4096.0, dtype=dtype)
        with torch.inference_mode():
            actual = module(x)

        oracle = (x.double() @ module.dequantize().double().t() + module.bias.double()).to(dtype)
        assert actual.dtype is dtype
        torch.testing.assert_close(actual, oracle, rtol=0, atol=0)
        if dtype is torch.float16:
            # The narrowed expression used to return -inf for this input.
            assert torch.isfinite(actual).all()


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_cuda_representable_wide_bias_keeps_fused_kernel(dtype, monkeypatch):
    """A wide buffer whose values fit the activation dtype must keep the fused kernel.

    The fused kernel accumulates in FP32 (FP64 for BF16) and adds the bias after
    the reduction, so narrowing an exactly representable bias cannot change the
    result. Skipping the kernel for every FP32 buffer would cost the decode path
    its native implementation.
    """

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("VPTQ_CUDA is CUDA-only")

    device = torch.device("cuda:0")
    weight, hessian = synthetic_problem(out_features=64, in_features=128, seed=71)
    qcfg = VPTQConfig(
        num_centroids=[-1, 64],
        num_res_centroids=[-1, 8],
        vector_lens=[-1, 4],
        kmeans_iters=8,
        enable_norm=True,
        enable_perm=True,
    )
    quantizer = build_quantizer(weight, qcfg, dtype=dtype)
    # Every value is an FP16-representable multiple of 0.5.
    bias = torch.tensor([0.5, -1.5, 2.0, -0.5] + [1.5] * (quantizer.layer.out_features - 4))
    quantizer.layer.bias = torch.nn.Parameter(bias.to(dtype=torch.float32))
    result, _ = quantizer.quantize_weight(
        weight.to(device=device, dtype=dtype), hessian.to(device), target_dtype=dtype
    )
    module = build_module(
        qcfg, weight.shape[1], weight.shape[0], dtype=dtype, linear_cls=VPTQCudaLinear
    ).to(device)
    module.pack(linear=quantizer.layer, vptq_result=result)
    assert module.bias.dtype is torch.float32

    from gptqmodel.utils.vptq_cuda import vptq_cuda_linear as real_vptq_cuda_linear

    fused_calls = []

    def record_fused_call(*args, **kwargs):
        fused_calls.append(True)
        return real_vptq_cuda_linear(*args, **kwargs)

    monkeypatch.setattr("gptqmodel.utils.vptq_cuda.vptq_cuda_linear", record_fused_call)

    activations = torch.randn(4, weight.shape[1], device=device, dtype=dtype)
    actual = module(activations)

    assert bool(fused_calls)
    assert actual.dtype is dtype
    # The fused kernel accumulates in FP32 (FP64 for BF16) and rounds once, so
    # its result is the activation-dtype rounding of a slightly different
    # partial-sum order than the FP64 oracle's. Comparing the two bitwise is a
    # natural rounding tie, not a precision regression: the measured spread is
    # at most 2 ULP of the activation dtype across random draws, and eager FP32
    # accumulation reproduces most draws exactly. Keep the oracle strict
    # (`2e-3`, the inference limit) instead of asserting a bit pattern the
    # kernel is not required to produce.
    oracle = (
        activations.double() @ module.dequantize().double().t() + module.bias.double()
    ).to(dtype)
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


def _checkpoint_bias_module(dtype):
    """Build a VPTQ layer whose FP32 buffer holds BF16-sourced checkpoint values."""

    module = (
        VPTQLinear(
            bits=1,
            in_features=64,
            out_features=64,
            bias=True,
            vector_lens=[-1, 4],
            num_centroids=[-1, 16],
            num_res_centroids=[-1, -1],
            group_size=64,
            group_num=-1,
            enable_norm=False,
            enable_perm=False,
            dtype=dtype,
        )
        .eval()
    )
    module.indices.zero_()
    module.centroids.weight.data.fill_(0.01)
    generator = torch.Generator().manual_seed(17)
    source = torch.randn(64, generator=generator, dtype=torch.bfloat16) * 0.02
    module.bias.data.copy_(source.to(module.bias.dtype))
    return module


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_bias_epilogue_captures_and_replays_live_values(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA graph capture requires a GPU")

    module = _checkpoint_bias_module(dtype).to("cuda:0")
    x = torch.full((1, 64), 4096.0, dtype=dtype, device="cuda:0")
    module.bias.data.fill_(0.5)

    with torch.inference_mode():
        module(x)  # Warm up kernels before graph capture.
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(x)
        graph.replay()
        torch.cuda.synchronize()

        for value in (0.5, -65537.0):
            module.bias.data.fill_(value)
            graph.replay()
            torch.cuda.synchronize()
            oracle = (
                x.double() @ module.dequantize().double().t() + module.bias.double()
            ).to(dtype)
            torch.testing.assert_close(captured, oracle, rtol=2e-3, atol=2e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_bias_epilogue_compiles_fullgraph_with_live_values(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA compilation requires a GPU")

    module = _checkpoint_bias_module(dtype).to("cuda:0")
    x = torch.full((1, 64), 4096.0, dtype=dtype, device="cuda:0")
    compiled = torch.compile(module, backend="eager", fullgraph=True)

    for value in (0.5, -65537.0):
        module.bias.data.fill_(value)
        with torch.inference_mode():
            actual = compiled(x)
        oracle = (
            x.double() @ module.dequantize().double().t() + module.bias.double()
        ).to(dtype)
        torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_representable_wide_bias_keeps_narrow_epilogue(dtype):
    """A wide buffer whose values fit the activation dtype must not open the FP32 path.

    The FP32 buffer exists so an out-of-range checkpoint bias survives packing.
    Taking ``linear_wide_bias`` for that buffer on every forward would copy the
    whole weight to FP32 for each call; an exactly representable value has to
    narrow back to the cheap epilogue instead.
    """

    module = _checkpoint_bias_module(dtype)
    assert module.bias.dtype is torch.float32
    from gptqmodel.nn_modules.qlinear._numerics import bias_narrows_losslessly

    assert bias_narrows_losslessly(module.bias, dtype)

    x = (torch.randn(2, 64, generator=torch.Generator().manual_seed(3)) * 0.5).to(dtype)
    oracle = (x.double() @ module.dequantize().double().t() + module.bias.double()).to(dtype)

    promoted = module._promote_stored_bias(x, module.bias)
    assert promoted.dtype is dtype

    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    # The exact cast cannot change a value, so the narrow epilogue matches the
    # FP64 oracle bitwise exactly like the wide one does.
    torch.testing.assert_close(actual, oracle, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_forward_consumes_the_exact_cast_gate(dtype, monkeypatch):
    """The forward must pass the promoted bias, not the stored FP32 buffer.

    ``_promote_stored_bias`` is only a win if ``VPTQLinear.forward`` uses its
    result. This pins the call site so deleting it cannot silently reopen the
    per-forward FP32 weight copy for every ordinary checkpoint bias.
    """

    module = _checkpoint_bias_module(dtype)
    seen = []
    original = vptq_torch_module.linear_fp32_reduce

    def tracked(x, weight, bias=None):
        seen.append(None if bias is None else bias.dtype)
        return original(x, weight, bias)

    monkeypatch.setattr(vptq_torch_module, "linear_fp32_reduce", tracked)
    x = torch.ones(1, 64, dtype=dtype)

    with torch.inference_mode():
        module(x)

    assert seen == [dtype]

    # An in-place, out-of-range write must reach the helper still wide.
    module.bias.data.fill_(-65537.0)
    seen.clear()
    with torch.inference_mode():
        module(x)

    assert seen == [torch.float32]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_unrepresentable_bias_still_opens_the_wide_epilogue(dtype):
    """The widening fix must not shrink the range the FP32 buffer was added for."""

    module = _checkpoint_bias_module(dtype)
    inexact = float(16 * 4096) + 1.0
    module.bias.data.fill_(inexact)

    x = torch.full((1, 8), 4096.0, dtype=dtype)
    promoted = module._promote_stored_bias(x, module.bias)

    assert promoted.dtype is torch.float32
    assert torch.equal(promoted, torch.full_like(promoted, inexact))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_inplace_bias_write_reenables_the_wide_epilogue(dtype):
    """An in-place bias write must not leave a stale narrow decision behind.

    ``.data.fill_`` does not bump a tensor's version counter, so a cached
    representability answer would keep an out-of-range value on the narrow
    epilogue and overflow it. The decision is therefore recomputed per call.
    """

    module = _checkpoint_bias_module(dtype)
    x = torch.ones(1, 64, dtype=dtype)
    module.bias.data.fill_(0.5)
    assert module._promote_stored_bias(x, module.bias).dtype is dtype

    # ``-65536 - 1`` is exact in neither FP16 nor BF16, so both dtypes must keep
    # the wide epilogue for it.
    inexact = -65537.0
    module.bias.data.fill_(inexact)
    promoted = module._promote_stored_bias(x, module.bias)

    assert promoted.dtype is torch.float32
    assert torch.equal(promoted, torch.full_like(promoted, inexact))


def test_vptq_deterministic_segment_sum_matches_reference():
    """The sorted reduction must agree with a float64 ``index_add_`` oracle."""

    torch.manual_seed(0)
    source = torch.randn(4096, 8)
    weights = torch.rand(4096)
    index = torch.randint(0, 257, (4096,))

    # The 1-D case is the ``counts`` reduction; the 2-D case is ``sums``.
    for value in (source, weights):
        reference = torch.zeros(257, *value.shape[1:], dtype=torch.float64).index_add_(
            0, index, value.double()
        )
        actual = vptq_module._deterministic_segment_sum(257, index, value)

        assert actual.shape == reference.shape
        relative = (actual.double() - reference).norm() / reference.norm()
        assert relative.item() < 1e-6
        used = torch.bincount(index, minlength=257) > 0
        assert torch.equal(actual[~used], torch.zeros_like(actual[~used]))
        assert torch.equal(
            actual, vptq_module._deterministic_segment_sum(257, index, value)
        )


def test_vptq_weighted_kmeans_does_not_toggle_global_determinism_across_threads():
    """Concurrent k-means must not leak ``torch.use_deterministic_algorithms``.

    The switch is process-global, not thread-local. #4142 wrapped the atomic
    ``index_add_`` reduction in a save/set/restore pair, but ``_weighted_kmeans``
    runs on ``DEVICE_THREAD_POOL`` workers, so interleaved restores could leave
    the flag enabled for the rest of the process. A thread that runs no k-means
    must never observe it enabled, and the caller's value must survive.
    """

    initial = torch.are_deterministic_algorithms_enabled()
    if initial:
        torch.use_deterministic_algorithms(False)

    generator = torch.Generator().manual_seed(0)
    data = torch.randn(4096, 8, generator=generator)
    weights = torch.rand(4096, generator=generator)

    stop = threading.Event()
    observed_true = []
    errors = []
    barrier = threading.Barrier(6)

    def observer():
        barrier.wait()
        seen = 0
        while not stop.is_set():
            seen += int(torch.are_deterministic_algorithms_enabled())
        observed_true.append(seen)

    def kmeans_worker():
        barrier.wait()
        try:
            for _ in range(20):
                _weighted_kmeans(data, 128, weights, iters=4, tol=0.0, seed=0)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def matmul_worker():
        barrier.wait()
        try:
            left = torch.randn(128, 128)
            right = torch.randn(128, 128)
            for _ in range(400):
                left @ right
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    workers = [threading.Thread(target=kmeans_worker) for _ in range(4)]
    workers.append(threading.Thread(target=matmul_worker))
    watcher = threading.Thread(target=observer)
    try:
        for thread in [watcher, *workers]:
            thread.start()
        for thread in workers:
            thread.join(timeout=120)
        assert not any(thread.is_alive() for thread in workers), "worker threads hung"
        stop.set()
        watcher.join(timeout=30)
        assert not watcher.is_alive(), "observer thread hung"

        assert not errors, errors
        assert observed_true == [0], (
            "a thread running no k-means observed deterministic algorithms enabled"
        )
        assert torch.are_deterministic_algorithms_enabled() is False
    finally:
        stop.set()
        for thread in [watcher, *workers]:
            if thread.is_alive():
                thread.join(timeout=5)
        torch.use_deterministic_algorithms(initial)


def test_norm_dim0_error_feedback_uses_channel_scaled_hessian(monkeypatch):
    """Per-column normalization needs ``D H D`` for error compensation.

    With ``norm_dim=0`` the weight is divided by one scale per input channel, so
    the reconstruction error in the original space is ``D * e``. The GPTQ
    compensation pass must therefore consume ``D H D`` while the reported loss
    still uses the original Hessian.
    """

    torch.manual_seed(7)
    rows, columns = 8, 32
    weight = torch.randn(rows, columns)
    basis = torch.randn(columns, columns)
    hessian = basis @ basis.T + torch.eye(columns) * 0.5

    qcfg = VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 8],
        num_res_centroids=[-1, -1],
        group_size=-1,
        group_num=-1,
        kmeans_iters=2,
        block_size=16,
        enable_norm=True,
        norm_dim=0,
        enable_perm=False,
    )
    quantizer = build_quantizer(weight, qcfg)
    captured = []
    original_inverse = quantizer._inverse_hessian_cholesky

    def spy(hessian):
        # `_vptq_pass` no longer recomputes the inverse itself; the matrix it
        # consumes is the argument to the single factorization per module.
        captured.append(hessian.detach().clone())
        return original_inverse(hessian)

    monkeypatch.setattr(quantizer, "_inverse_hessian_cholesky", spy)
    quantizer.quantize_weight(weight, hessian)

    assert captured, "the quantizer never ran the error-feedback pass"
    weight_min = weight.amin(dim=0)
    weight_max = weight.amax(dim=0)
    channel_scale = (weight_max - weight_min).clamp_min(1e-12)
    normalized_hessian = (hessian / torch.diagonal(hessian).mean()).to(torch.float64)
    channel_scale = channel_scale.to(dtype=normalized_hessian.dtype)
    expected = (
        normalized_hessian
        * channel_scale.unsqueeze(0)
        * channel_scale.unsqueeze(1)
    )
    assert torch.allclose(captured[0], expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# free-threaded compilation
# ---------------------------------------------------------------------------
def _compile_probe_config():
    return VPTQConfig(
        vector_lens=[-1, 4],
        num_centroids=[-1, 4],
        num_res_centroids=[-1, -1],
        kmeans_iters=2,
        enable_norm=False,
        enable_perm=False,
        group_num=4,
    )


def test_vptq_per_layer_compile_is_skipped_when_the_gil_is_disabled(monkeypatch):
    """#5228: one code object traced per layer is not safe under free-threading.

    A per-module wrapper of ``VPTQLinear.dequantize`` makes dynamo trace and
    guard the same code object once per layer; a compiled call on one layer can
    then read the cache entry another thread is tracing and return silently
    wrong tensors. The eager method must stay reachable and ``optimize()`` must
    still report success.
    """

    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(fn)
        return fn

    monkeypatch.setattr(vptq_torch_module, "has_gil_disabled", lambda: True)
    monkeypatch.setattr(vptq_torch_module, "torch_compile", fake_compile)

    module = build_module(_compile_probe_config(), 64, 8, dtype=torch.float32)
    module.optimize()

    assert module.optimized is True
    assert calls == []
    assert module.dequantize.__func__ is VPTQLinear.dequantize


def test_vptq_per_layer_compile_runs_when_the_gil_is_enabled(monkeypatch):
    """The skip is scoped to free-threaded processes; a GIL build still compiles."""

    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(fn)
        return fn

    monkeypatch.setattr(vptq_torch_module, "has_gil_disabled", lambda: False)
    monkeypatch.setattr(vptq_torch_module, "torch_compile", fake_compile)

    module = build_module(_compile_probe_config(), 64, 8, dtype=torch.float32)
    module.optimize()

    assert module.optimized is True
    assert len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for the large-codebook screening path")
def test_vptq_prepares_one_screen_per_fixed_codebook_group(monkeypatch):
    """Two distinct fixed codebooks should each be prepared once for the pass."""
    device = torch.device("cuda")
    rows, cols, vector_len, group_size = 576, 12, 8, 6
    layer = torch.nn.Linear(cols, rows, bias=False, device=device)
    solver = VPTQ(layer, VPTQConfig(vector_lens=[-1, vector_len], num_centroids=[-1, 8192]))
    solver._outlier_size = 0
    solver._group_size = group_size
    generator = torch.Generator(device=device).manual_seed(8374)
    codebooks = {
        group: torch.randn((8192, vector_len), generator=generator, device=device)
        for group in (1, 2)
    }
    expected = torch.arange(rows // vector_len, device=device)[:, None] + torch.arange(cols, device=device)
    weight = torch.cat([
        codebooks[group][expected[:, (group - 1) * group_size : group * group_size]]
        .transpose(1, 2).reshape(rows, group_size)
        for group in (1, 2)
    ], dim=1)
    calls = []
    prepare = vptq_module._screen_setup

    def record(centroids, data):
        calls.append(centroids.data_ptr())
        return prepare(centroids, data)

    monkeypatch.setattr(vptq_module, "_screen_setup", record)
    actual, _, indices, _ = solver._vptq_pass(
        weight=weight,
        inv_hessian=torch.eye(cols, device=device),
        group_bounds=[(0, 0), (0, group_size), (group_size, cols)],
        vector_lens=(-1, vector_len),
        centroids=codebooks,
        res_centroids=None,
        enable_residual=False,
    )

    torch.testing.assert_close(actual, weight, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat((indices[1], indices[2]), dim=1), expected, rtol=0, atol=0)
    assert calls == [codebooks[group].data_ptr() for group in (1, 2)]


@pytest.mark.parametrize(("index_bits", "res_bits"), [(4, 0), (12, 4), (13, 3), (5, 3), (17, 15), (7, 3)])
def test_vptq_aligned_unpack_reads_each_word_without_index_gathers(index_bits, res_bits):
    total_bits = index_bits + res_bits
    num_elements = 11
    num_words = (num_elements * total_bits + 31) // 32
    stream_words = [(-1 if i % 2 else -19088744) + i for i in range(num_words)]
    packed = torch.tensor([stream_words], dtype=torch.int32)
    stream = sum((word & 0xFFFFFFFF) << (32 * i) for i, word in enumerate(stream_words))
    base = [(stream >> (i * total_bits)) & ((1 << index_bits) - 1) for i in range(num_elements)]
    residual = [
        (stream >> (i * total_bits + index_bits)) & ((1 << res_bits) - 1)
        for i in range(num_elements)
    ]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        got_base, got_residual = unpack_vptq_indices(packed, index_bits, num_elements, res_bits=res_bits)
    assert got_base.tolist() == [base]
    if res_bits:
        assert got_residual.tolist() == [residual]
    else:
        assert got_residual is None
    gathers = sum(evt.count for evt in profile.key_averages() if evt.key == "aten::index")
    assert gathers == (0 if 32 % total_bits == 0 else 2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vptq_row_normalized_assignments_minimize_stored_codebook_error(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(8019)
    gains = torch.tensor([0.01, 4.0, 0.02, 8.0, 0.03, 12.0, 0.04, 16.0])
    weight = (torch.randn(8, 32, generator=generator) * gains[:, None]).to(device=device, dtype=dtype)
    layer = torch.nn.Linear(32, 8, bias=False, dtype=dtype, device=device)
    layer.weight.data.copy_(weight)
    config = VPTQConfig(
        enable_norm=True, norm_dim=1, enable_perm=False, vector_lens=[-1, 2],
        num_centroids=[-1, 4], num_res_centroids=[-1, -1],
        kmeans_mode="hessian", kmeans_iters=12, group_size=32, block_size=32,
    )
    solver = VPTQ(layer, config)
    solver.add_batch(torch.eye(32, device=device))
    result, _, _ = solver.quantize()
    assert result.stats["fallback"] is False

    packed = build_module(config, 32, 8, dtype=dtype)
    packed.pack(linear=layer, vptq_result=result)
    torch.testing.assert_close(packed.dequantize().to(device), result.quantized_weight, rtol=0, atol=0)

    scale = result.weight_scale.to(dtype).double().reshape(4, 2)
    bias = result.weight_bias.to(dtype).double().reshape(4, 2)
    candidates = result.centroids[1].double().unsqueeze(0) * scale.unsqueeze(1) + bias.unsqueeze(1)
    indices = result.indices[1].long()
    replay = candidates.gather(1, indices.unsqueeze(-1).expand(-1, -1, 2))
    replay = replay.transpose(1, 2).reshape_as(weight).to(dtype)
    torch.testing.assert_close(replay, result.quantized_weight, rtol=1e-6, atol=2e-6)

    target_vectors = weight.double().reshape(4, 2, 32).transpose(1, 2)
    distances = (target_vectors.unsqueeze(2) - candidates.unsqueeze(1)).square().sum(-1)
    chosen = distances.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(chosen, distances.amin(dim=-1), rtol=1e-12, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_row_normalized_codebook_fit_minimizes_stored_weight_error(device):
    """Codebook training must use the same row scales as assignment and decode."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(8020)
    gains = torch.tensor([1.0, 1000.0] * 4, device=device)
    base = torch.rand(8, 32, generator=generator).to(device)
    weight = (base * gains[:, None]).float()
    layer = torch.nn.Linear(32, 8, bias=False, device=device)
    layer.weight.data.copy_(weight)
    config = VPTQConfig(
        enable_norm=True, norm_dim=1, enable_perm=False, vector_lens=[-1, 2],
        num_centroids=[-1, 4], num_res_centroids=[-1, -1],
        kmeans_mode="hessian", kmeans_iters=30, kmeans_tol=1e-8,
        group_size=32, block_size=32,
    )
    solver = VPTQ(layer, config)
    solver.add_batch(torch.eye(32, device=device))
    result, _, _ = solver.quantize()
    assert result.stats["fallback"] is False

    # Independent FP64 oracle: one weighted Lloyd assignment + centroid mean
    # step in the stored weight space. A codebook trained on the true objective
    # is already stationary, so this step cannot materially reduce its SSE.
    centroids = result.centroids[1].to(device=device, dtype=torch.float64)
    scale = result.weight_scale.to(device=device, dtype=torch.float64)
    bias = result.weight_bias.to(device=device, dtype=torch.float64)
    normalized = (weight.to(torch.float64) - bias[:, None]) / scale[:, None]
    vectors, _ = _matrix_to_vectors(normalized, 2)
    component_scale, _ = _matrix_to_vectors(scale.unsqueeze(1), 2)
    component_scale = component_scale.repeat(32, 1)

    distance = (
        (vectors[:, None, :] - centroids[None, :, :]) * component_scale[:, None, :]
    ).square().sum(dim=-1)
    before, assignment = distance.min(dim=1)
    refined = centroids.clone()
    for index in range(centroids.shape[0]):
        members = assignment == index
        if bool(members.any()):
            member_weights = component_scale[members].square()
            refined[index] = (
                (vectors[members] * member_weights).sum(dim=0)
                / member_weights.sum(dim=0)
            )
    after = (
        (vectors[:, None, :] - refined[None, :, :]) * component_scale[:, None, :]
    ).square().sum(dim=-1).min(dim=1).values
    improvement = float((before.sum() - after.sum()) / before.sum())
    assert improvement <= 0.01, (
        "row-normalized codebook is not stationary under the stored-weight "
        f"objective: one weighted Lloyd step reduces SSE by {improvement:.3%}"
    )


def test_vptq_weighted_kmeans_weights_centroid_update_by_component_scale():
    """The centroid update must minimize the same scaled objective as assignment."""

    data = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    component_scale = torch.tensor([[1.0, 1.0], [3.0, 1.0]])
    centroids, assignment = _weighted_kmeans(
        data,
        1,
        None,
        iters=2,
        tol=0.0,
        seed=0,
        component_scale=component_scale,
    )
    assert assignment.tolist() == [0, 0]
    # Weighted mean is (1*0 + 9*2) / (1 + 9) = 1.8, not the unweighted 1.0.
    torch.testing.assert_close(
        centroids, torch.tensor([[1.8, 0.0]]), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_row_normalized_codebook_fit_weights_centroids_by_row_scale(device):
    """Row blocks with different scales must weight the centroid update."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(8020)
    gains = torch.tensor(
        [1.0, 1.0, 1000.0, 1000.0, 1.0, 1.0, 1000.0, 1000.0], device=device
    )
    base = torch.rand(8, 32, generator=generator).to(device)
    weight = (base * gains[:, None]).float()
    layer = torch.nn.Linear(32, 8, bias=False, device=device)
    layer.weight.data.copy_(weight)
    config = VPTQConfig(
        enable_norm=True, norm_dim=1, enable_perm=False, vector_lens=[-1, 2],
        num_centroids=[-1, 4], num_res_centroids=[-1, -1],
        kmeans_mode="hessian", kmeans_iters=30, kmeans_tol=1e-8,
        group_size=32, block_size=32,
    )
    solver = VPTQ(layer, config)
    solver.add_batch(torch.eye(32, device=device))
    result, _, _ = solver.quantize()
    assert result.stats["fallback"] is False

    # Independent FP64 oracle: one weighted Lloyd assignment + weighted mean
    # step. The component scale is squared because the stored-weight objective
    # is sum_j (s_j * (x_j - c_j))^2.
    centroids = result.centroids[1].to(device=device, dtype=torch.float64)
    scale = result.weight_scale.to(device=device, dtype=torch.float64)
    bias = result.weight_bias.to(device=device, dtype=torch.float64)
    normalized = (weight.to(torch.float64) - bias[:, None]) / scale[:, None]
    vectors, _ = _matrix_to_vectors(normalized, 2)
    component_scale, _ = _matrix_to_vectors(scale.unsqueeze(1), 2)
    component_scale = component_scale.repeat(32, 1)
    component_weights = component_scale.square()

    distance = (
        (vectors[:, None, :] - centroids[None, :, :]) * component_scale[:, None, :]
    ).square().sum(dim=-1)
    before, assignment = distance.min(dim=1)
    refined = centroids.clone()
    for index in range(centroids.shape[0]):
        members = assignment == index
        if bool(members.any()):
            member_weights = component_weights[members]
            refined[index] = (
                (vectors[members] * member_weights).sum(dim=0)
                / member_weights.sum(dim=0)
            )
    after = (
        (vectors[:, None, :] - refined[None, :, :]) * component_scale[:, None, :]
    ).square().sum(dim=-1).min(dim=1).values
    improvement = float((before.sum() - after.sum()) / before.sum())
    assert improvement <= 0.01, (
        "row-normalized codebook is not stationary under the stored-weight "
        f"objective: one weighted Lloyd step reduces SSE by {improvement:.3%}"
    )
