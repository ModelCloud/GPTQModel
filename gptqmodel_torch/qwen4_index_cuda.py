# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixed-size Qwen4 indexer for single-token CUDA graph replay."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from cuda.bindings import driver

from ._nvrtc import _check, compile_cuda
from .qwen4_ops import apply_rotary_pos_emb


@dataclass(frozen=True)
class IndexTraits:
    width: int = 64
    kv_heads: int = 2
    index_heads: int = 2
    rotary_width: int = 32
    group_size: int = 2
    group_budget: int = 2
    dtype: torch.dtype = torch.bfloat16


@lru_cache(maxsize=None)
def _kernels(device, compact_kv):
    major, minor = torch.cuda.get_device_capability(device)
    module, pool = compile_cuda(
        Path(__file__).with_name("csrc") / "qwen4_index.cu",
        b"cutlass_index_pool",
        [f"-arch=sm_{major}{minor}", f"-DCOMPACT_KV={int(compact_kv)}"],
    )
    rank = _check(driver.cuModuleGetFunction(module, b"cutlass_index_rank"))
    select = _check(driver.cuModuleGetFunction(module, b"cutlass_index_select"))
    return module, pool, rank, select


class IndexedState:
    traits = IndexTraits()

    def __init__(self, batch, capacity, device, *, compact_kv=True):
        if type(compact_kv) is not bool or not 1 <= batch <= 65535 or capacity < 2 or batch * capacity * 128 >= 2**31:
            raise ValueError("Invalid indexed decode dimensions")
        self._compact_kv = compact_kv
        self.batch, self.capacity, self.device = batch, capacity, device
        with torch.cuda.device(device):
            self.module, self.pool, self.rank, self.select = _kernels(device, compact_kv)
        self.keys = torch.zeros(batch, 2, capacity, 64, device=device, dtype=torch.bfloat16)
        self.values = torch.zeros_like(self.keys)
        self.centers = self.keys.new_empty(batch, capacity // 2, 64)
        self.tail = self.keys.new_empty(batch, 128)
        self.partial = torch.empty(batch, 512, 2, device=device, dtype=torch.int32)

    def attend(self, position, indexer, hidden, phases, key, value):
        b = self.batch
        if torch.is_grad_enabled():
            raise RuntimeError("Indexed CUDA decode requires inference")
        projected = indexer.index_qk_proj(hidden).unflatten(-1, (-1, 64))
        query = apply_rotary_pos_emb(
            indexer.q_norm(projected[..., :-1, :]), cos=phases[0], sin=phases[1], unsqueeze_dim=2
        )
        history = torch.cat((projected[..., -1, :], *phases), dim=-1)
        pooled = torch.empty_like(history)
        if (
            position.shape != (1,)
            or position.dtype != torch.long
            or position.device != self.device
            or position.is_neg()
            or history.shape != (b, 1, 128)
            or query.shape != (b, 1, 2, 64)
            or key.shape != (b, 2, 1, 64)
            or value.shape != key.shape
        ):
            raise ValueError("Incompatible single-token indexer operands")

        def launch(fn, grid, threads, *args):
            if any(x.device != self.device or not x.is_contiguous() or x.is_neg() for x in args):
                raise ValueError("Expected contiguous indexed operands on the decode device")
            params = (position.data_ptr(), *(x.data_ptr() for x in args), self.capacity)
            types = (ctypes.c_void_p,) * (len(args) + 1) + (ctypes.c_int,)
            with torch.cuda.device(self.device):
                _check(
                    driver.cuLaunchKernel(
                        fn,
                        *grid,
                        1,
                        threads,
                        1,
                        1,
                        0,
                        torch.cuda.current_stream(self.device).cuda_stream,
                        (params, types),
                        0,
                    )
                )

        if any(x.dtype != torch.bfloat16 for x in (history, query, key, value)):
            raise ValueError("Expected BF16 indexer operands")
        launch(
            self.pool,
            (b, 1),
            128,
            history,
            self.tail,
            pooled,
            key.contiguous(),
            value.contiguous(),
            self.keys,
            self.values,
        )
        mean, cos, sin = pooled.split((64, 32, 32), dim=-1)
        center = apply_rotary_pos_emb(indexer.k_norm(mean)[:, None], cos=cos, sin=sin)
        if center.shape != (b, 1, 1, 64) or center.dtype != torch.bfloat16:
            raise ValueError("Unexpected pooled center geometry")
        launch(self.rank, (32, b), 256, query.contiguous(), center.contiguous(), self.centers, self.partial)
        if self._compact_kv:
            k = key.new_empty(b, 2, 5, 64)
            v = torch.empty_like(k)
            allowed = torch.empty(b, 1, 1, 5, dtype=torch.bool, device=self.device)
            launch(self.select, (b, 1), 256, self.partial, self.keys, self.values, k, v, allowed)
            return k, v, allowed
        allowed = torch.empty(b, 1, 1, self.capacity, dtype=torch.bool, device=self.device)
        launch(self.select, (b, 1), 256, self.partial, allowed)
        return self.keys, self.values, allowed
