# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory-safety regression tests for VPTQ CUDA ops and state validation (#6821).

Verifies that direct callers of ``vptq_dequantize`` / ``vptq_linear`` and
``VPTQLinear._validate_loaded_state`` reject undersized codebooks, index
tables, permutations, normalization vectors, and out-of-range packed indices
for non-power-of-two codebooks.
"""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.utils.rocm import IS_ROCM
from gptqmodel.utils.vptq import pack_vptq_indices
from gptqmodel.utils.vptq_cuda import (
    vptq_cuda_dequantize,
    vptq_cuda_linear,
    vptq_cuda_runtime_available,
    vptq_cuda_runtime_error,
)


def _require_vptq_cuda():
    if IS_ROCM or not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if not vptq_cuda_runtime_available():
        pytest.skip(vptq_cuda_runtime_error() or "VPTQ CUDA runtime unavailable")


def _cuda_fixture(
    *,
    in_features=16,
    out_features=16,
    group_size=6,
    vector_len=4,
    outlier_size=4,
    outlier_vector_len=4,
    num_centroids=4,
    num_res_centroids=4,
    index_bits=2,
    res_bits=2,
    norm_dim=0,
):
    device = torch.device("cuda", 0)
    dtype = torch.float16
    main_channels = in_features - outlier_size
    groups = (main_channels + group_size - 1) // group_size
    num_indices = (out_features + vector_len - 1) // vector_len
    main_codes = torch.zeros((groups, num_indices, group_size), dtype=torch.int64, device=device)
    res_codes = (
        torch.zeros((groups, num_indices, group_size), dtype=torch.int64, device=device)
        if res_bits > 0
        else None
    )
    indices = pack_vptq_indices(
        main_codes, index_bits, res_indices=res_codes, res_bits=res_bits
    ).contiguous()
    centroids = torch.ones((groups, num_centroids * vector_len), dtype=dtype, device=device)
    res_centroids = (
        torch.zeros((groups, num_res_centroids * vector_len), dtype=dtype, device=device)
        if res_bits > 0
        else None
    )
    outlier_vectors = (out_features + outlier_vector_len - 1) // outlier_vector_len
    outlier_indices = (
        torch.zeros((1, outlier_vectors, outlier_size), dtype=torch.int32, device=device)
        if outlier_size > 0
        else None
    )
    outlier_centroids = (
        torch.ones((1, 2 * outlier_vector_len), dtype=dtype, device=device)
        if outlier_size > 0
        else None
    )
    inverse_perm = torch.arange(in_features, dtype=torch.int32, device=device)
    norm_len = in_features if norm_dim == 0 else out_features
    weight_scale = torch.ones((norm_len,), dtype=dtype, device=device)
    weight_bias = torch.zeros((norm_len,), dtype=dtype, device=device)
    x = torch.ones((2, in_features), dtype=dtype, device=device)
    bias = torch.zeros((out_features,), dtype=dtype, device=device)
    meta = {
        "group_size": group_size,
        "in_features": in_features,
        "out_features": out_features,
        "vector_len": vector_len,
        "outlier_size": outlier_size,
        "outlier_vector_len": outlier_vector_len,
        "num_centroids": num_centroids,
        "num_res_centroids": num_res_centroids,
        "index_bits": index_bits,
        "res_bits": res_bits,
        "norm_dim": norm_dim,
    }
    return {
        "x": x,
        "indices": indices,
        "centroids": centroids,
        "res_centroids": res_centroids,
        "outlier_indices": outlier_indices,
        "outlier_centroids": outlier_centroids,
        "inverse_perm": inverse_perm,
        "weight_scale": weight_scale,
        "weight_bias": weight_bias,
        "bias": bias,
        "meta": meta,
    }


def _call_both(f):
    w = vptq_cuda_dequantize(
        f["indices"],
        f["centroids"],
        f["res_centroids"],
        f["outlier_indices"],
        f["outlier_centroids"],
        f["inverse_perm"],
        f["weight_scale"],
        f["weight_bias"],
        **f["meta"],
    )
    y = vptq_cuda_linear(
        f["x"],
        f["indices"],
        f["centroids"],
        f["res_centroids"],
        f["outlier_indices"],
        f["outlier_centroids"],
        f["inverse_perm"],
        f["weight_scale"],
        f["weight_bias"],
        f["bias"],
        **f["meta"],
    )
    return w, y


@pytest.mark.cuda
def test_vptq_cuda_valid_dequantize_and_linear():
    _require_vptq_cuda()
    for norm_dim in (0, 1):
        f = _cuda_fixture(norm_dim=norm_dim)
        w, y = _call_both(f)
        torch.cuda.synchronize()
        assert w.shape == (f["meta"]["out_features"], f["meta"]["in_features"])
        assert y.shape == (2, f["meta"]["out_features"])
        assert torch.isfinite(w.float()).all()
        assert torch.isfinite(y.float()).all()


@pytest.mark.cuda
def test_vptq_cuda_graph_replays_with_index_checks():
    _require_vptq_cuda()
    f = _cuda_fixture(num_centroids=3, num_res_centroids=3)
    _call_both(f)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w, y = _call_both(f)

    f["x"].fill_(2)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(w, torch.ones_like(w))
    torch.testing.assert_close(y, torch.full_like(y, 2 * f["meta"]["in_features"]))


@pytest.mark.cuda
@pytest.mark.parametrize("op", ["dequantize", "linear"])
def test_vptq_cuda_rejects_undersized_tables_and_bad_perm(op):
    _require_vptq_cuda()

    def invoke(f):
        if op == "dequantize":
            return vptq_cuda_dequantize(
                f["indices"],
                f["centroids"],
                f["res_centroids"],
                f["outlier_indices"],
                f["outlier_centroids"],
                f["inverse_perm"],
                f["weight_scale"],
                f["weight_bias"],
                **f["meta"],
            )
        return vptq_cuda_linear(
            f["x"],
            f["indices"],
            f["centroids"],
            f["res_centroids"],
            f["outlier_indices"],
            f["outlier_centroids"],
            f["inverse_perm"],
            f["weight_scale"],
            f["weight_bias"],
            f["bias"],
            **f["meta"],
        )

    # Short indices output vectors
    f = _cuda_fixture()
    f["indices"] = f["indices"][:, :-1, :].contiguous()
    with pytest.raises(RuntimeError, match="output vectors"):
        invoke(f)

    f = _cuda_fixture()
    f["indices"] = torch.cat((f["indices"], f["indices"][:, :1, :]), dim=1)
    with pytest.raises(RuntimeError, match="output vectors"):
        invoke(f)

    # Short indices groups
    f = _cuda_fixture()
    f["indices"] = f["indices"][:-1, :, :].contiguous()
    with pytest.raises(RuntimeError, match="groups"):
        invoke(f)

    # Short centroids
    f = _cuda_fixture()
    f["centroids"] = f["centroids"][:, :-1].contiguous()
    with pytest.raises(RuntimeError, match="centroids"):
        invoke(f)

    # Short res_centroids
    f = _cuda_fixture()
    f["res_centroids"] = f["res_centroids"][:, :-1].contiguous()
    with pytest.raises(RuntimeError, match="residual centroids"):
        invoke(f)

    # Short outlier_indices
    f = _cuda_fixture()
    f["outlier_indices"] = f["outlier_indices"][:, :-1, :].contiguous()
    with pytest.raises(RuntimeError, match="outlier_indices"):
        invoke(f)

    # Short weight_scale (norm_dim=0 and norm_dim=1)
    for norm_dim in (0, 1):
        f = _cuda_fixture(norm_dim=norm_dim)
        f["weight_scale"] = f["weight_scale"][:-1].contiguous()
        with pytest.raises(RuntimeError, match="weight_scale"):
            invoke(f)

    # Short inverse_perm and out-of-range inverse_perm values
    f = _cuda_fixture()
    f["inverse_perm"] = f["inverse_perm"][:-1].contiguous()
    with pytest.raises(RuntimeError, match="inverse_perm"):
        invoke(f)

    for bad_val in (-1, 16):
        f = _cuda_fixture()
        f["inverse_perm"][0] = bad_val
        with pytest.raises(RuntimeError, match="inverse_perm is outside"):
            invoke(f)


@pytest.mark.cuda
@pytest.mark.parametrize("op", ["dequantize", "linear"])
def test_vptq_cuda_rejects_non_power_of_two_packed_oob_indices(op):
    _require_vptq_cuda()
    # num_centroids=3 requires index_bits=2, so packed code 3 is OOB.
    f = _cuda_fixture(
        num_centroids=3,
        num_res_centroids=3,
        index_bits=2,
        res_bits=2,
    )
    device = f["indices"].device
    groups, num_indices, _ = f["indices"].shape
    group_size = f["meta"]["group_size"]

    # Valid codes in [0, 2] succeed
    ok_main = torch.full((groups, num_indices, group_size), 2, dtype=torch.int64, device=device)
    ok_res = torch.full((groups, num_indices, group_size), 2, dtype=torch.int64, device=device)
    f["indices"] = pack_vptq_indices(ok_main, 2, res_indices=ok_res, res_bits=2).contiguous()
    _call_both(f)
    torch.cuda.synchronize()

    # Out-of-range main index (3 >= 3) rejected
    bad_main = ok_main.clone()
    bad_main[-1, -1, -1] = 3
    f["indices"] = pack_vptq_indices(bad_main, 2, res_indices=ok_res, res_bits=2).contiguous()
    with pytest.raises(RuntimeError, match="packed index is outside"):
        if op == "dequantize":
            vptq_cuda_dequantize(
                f["indices"], f["centroids"], f["res_centroids"],
                f["outlier_indices"], f["outlier_centroids"], f["inverse_perm"],
                f["weight_scale"], f["weight_bias"], **f["meta"],
            )
        else:
            vptq_cuda_linear(
                f["x"], f["indices"], f["centroids"], f["res_centroids"],
                f["outlier_indices"], f["outlier_centroids"], f["inverse_perm"],
                f["weight_scale"], f["weight_bias"], f["bias"], **f["meta"],
            )

    # Out-of-range residual index (3 >= 3) rejected
    bad_res = ok_res.clone()
    bad_res[-1, -1, -1] = 3
    f["indices"] = pack_vptq_indices(ok_main, 2, res_indices=bad_res, res_bits=2).contiguous()
    with pytest.raises(RuntimeError, match="packed index is outside"):
        if op == "dequantize":
            vptq_cuda_dequantize(
                f["indices"], f["centroids"], f["res_centroids"],
                f["outlier_indices"], f["outlier_centroids"], f["inverse_perm"],
                f["weight_scale"], f["weight_bias"], **f["meta"],
            )
        else:
            vptq_cuda_linear(
                f["x"], f["indices"], f["centroids"], f["res_centroids"],
                f["outlier_indices"], f["outlier_centroids"], f["inverse_perm"],
                f["weight_scale"], f["weight_bias"], f["bias"], **f["meta"],
            )


def test_validate_loaded_state_checks_codebook_sizes_and_packed_bounds():
    main_codes = torch.full((1, 2, 4), 2, dtype=torch.int64)
    res_codes = torch.full((1, 2, 4), 2, dtype=torch.int64)
    packed_ok = pack_vptq_indices(main_codes, 2, res_indices=res_codes, res_bits=2)

    def make_state(**overrides):
        base = {
            "name": "proj",
            "in_features": 6,
            "out_features": 8,
            "group_num": 1,
            "group_size": 4,
            "num_indices": 2,
            "packed_words": packed_ok.shape[-1],
            "vector_len": 4,
            "num_centroids": 3,
            "index_bits": 2,
            "enable_residual": True,
            "num_res_centroids": 3,
            "res_index_bits": 2,
            "enable_outlier": True,
            "outlier_size": 2,
            "outlier_vector_len": 4,
            "outlier_num_indices": 2,
            "outlier_num_centroids": 2,
            "enable_norm": True,
            "norm_dim": 0,
            "enable_perm": True,
            "indices": packed_ok.clone(),
            "centroids": SimpleNamespace(weight=torch.zeros((1, 3 * 4))),
            "res_centroids": SimpleNamespace(weight=torch.zeros((1, 3 * 4))),
            "outlier_indices": torch.zeros((1, 2, 2), dtype=torch.int32),
            "outlier_centroids": SimpleNamespace(weight=torch.zeros((1, 2 * 4))),
            "weight_scale": torch.ones((6,)),
            "weight_bias": torch.zeros((6,)),
            "perm": torch.arange(6, dtype=torch.int32),
            "inverse_perm": torch.arange(6, dtype=torch.int32),
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    VPTQLinear._validate_loaded_state(make_state())

    with pytest.raises(ValueError, match="`centroids`"):
        VPTQLinear._validate_loaded_state(make_state(centroids=SimpleNamespace(weight=torch.zeros((1, 8)))))

    with pytest.raises(ValueError, match="`res_centroids`"):
        VPTQLinear._validate_loaded_state(make_state(res_centroids=SimpleNamespace(weight=torch.zeros((1, 8)))))

    with pytest.raises(ValueError, match="`outlier_indices`"):
        VPTQLinear._validate_loaded_state(make_state(outlier_indices=torch.zeros((1, 1, 2), dtype=torch.int32)))

    with pytest.raises(ValueError, match="`outlier_centroids`"):
        VPTQLinear._validate_loaded_state(make_state(outlier_centroids=SimpleNamespace(weight=torch.zeros((1, 4)))))

    with pytest.raises(ValueError, match="`weight_scale`"):
        VPTQLinear._validate_loaded_state(make_state(weight_scale=torch.ones((5,))))

    with pytest.raises(ValueError, match="`perm`"):
        VPTQLinear._validate_loaded_state(make_state(perm=torch.arange(5, dtype=torch.int32)))

    bad_main = main_codes.clone()
    bad_main[0, 1, 3] = 3
    with pytest.raises(ValueError, match="packed main index"):
        VPTQLinear._validate_loaded_state(
            make_state(indices=pack_vptq_indices(bad_main, 2, res_indices=res_codes, res_bits=2))
        )

    bad_res = res_codes.clone()
    bad_res[0, 1, 3] = 3
    with pytest.raises(ValueError, match="packed residual index"):
        VPTQLinear._validate_loaded_state(
            make_state(indices=pack_vptq_indices(main_codes, 2, res_indices=bad_res, res_bits=2))
        )
