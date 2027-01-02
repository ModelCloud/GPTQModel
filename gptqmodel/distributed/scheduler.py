# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Replica-affine continuous generation with a rank-zero admission queue."""

import math
import struct
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class _Request:
    serial: int
    replica: int
    prompt: torch.Tensor
    remaining: int
    reservation: int
    temperature: float
    seed: int
    eos: int | None
    active: bool = False


@dataclass
class _Batch:
    serials: list[int]
    ids: torch.Tensor
    temperature: float
    generators: list[torch.Generator] | None
    cache: object = None

    def retain(self, active):
        keep = [i for i, serial in enumerate(self.serials) if serial in active]
        if not keep:
            return False
        if len(keep) < len(self.serials):
            indices = torch.tensor(keep, device=self.ids.device)
            self.ids = self.ids.index_select(0, indices)
            self.cache.batch_select_indices(indices)
            self.serials = [self.serials[i] for i in keep]
            if self.generators is not None:
                self.generators = [self.generators[i] for i in keep]
        return True


class DistributedScheduler:
    """Submit and cancel on rank zero between steps. All ranks call running and step in order.

    Each step returns one token per admitted request on rank zero. A replica may
    run several forwards for unequal prompt lengths or different temperatures.
    Cache capacity is reserved in logical tokens for the full request lifetime.
    """

    def __init__(self, engine, *, max_batch_size=1, max_cache_tokens=None):
        for limit in (max_batch_size, max_cache_tokens if max_cache_tokens is not None else 1):
            if type(limit) is not int or limit < 1:
                raise ValueError("Batch and cache capacities must be positive integers")
        self.engine = engine
        self.context = engine.context
        self.topology = self.context.topology
        self.max_batch_size = max_batch_size
        self.max_cache_tokens = max_cache_tokens
        self._serial = 0
        self._requests = {}
        self._batches = []

    def _driver(self):
        if self.topology.rank != 0:
            raise RuntimeError("Only global rank zero owns the request queue")

    @property
    def has_pending(self):
        self._driver()
        return bool(self._requests)

    def submit(self, request_id, input_ids, *, max_new_tokens, temperature=0.0, seed=0, eos_token_id=None):
        """Assign a prompt to one replica. Return its DP coordinate."""
        self._driver()
        if not isinstance(request_id, str) or not request_id or request_id in self._requests:
            raise ValueError("Expected a unique nonempty string request ID")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Expected a nonnegative signed 64-bit seed")
        if eos_token_id is not None and (type(eos_token_id) is not int or eos_token_id < 0):
            raise ValueError("Invalid eos_token_id")
        prompt = torch.as_tensor(input_ids, device="cpu")
        if (
            prompt.ndim != 1
            or prompt.numel() == 0
            or prompt.dtype not in (torch.int32, torch.int64)
            or prompt.min() < 0
        ):
            raise ValueError("Expected a nonempty vector of nonnegative token IDs")
        required = prompt.numel() + max_new_tokens
        if self.max_cache_tokens is not None and required > self.max_cache_tokens:
            raise ValueError("Request exceeds per-replica cache capacity")
        load = [0] * self.topology.dp_size
        slots = [0] * self.topology.dp_size
        for req in self._requests.values():
            load[req.replica] += req.reservation
            slots[req.replica] += 1

        def priority(replica):
            full = slots[replica] >= self.max_batch_size or (
                self.max_cache_tokens is not None and load[replica] + required > self.max_cache_tokens
            )
            return full, load[replica], replica

        replica = min(range(self.topology.dp_size), key=priority)
        self._serial += 1
        self._requests[request_id] = _Request(
            self._serial,
            replica,
            prompt.to(dtype=torch.long, copy=True),
            max_new_tokens,
            required,
            temperature,
            seed,
            eos_token_id,
        )
        return replica

    def cancel(self, request_id):
        """Withdraw an active or queued request before the next collective."""
        self._driver()
        return self._requests.pop(request_id, None) is not None

    def running(self):
        pending = bool(self._requests)
        if self.topology.world_size > 1:
            flag = torch.tensor(pending, device=self.context.device, dtype=torch.int32)
            dist.broadcast(flag, src=0)
            pending = bool(flag.item())
        if not pending:
            self._batches.clear()
        return pending

    def _admit(self):
        # Preserve all existing reservations before filling vacancies in submission order.
        rows = [[] for _ in range(self.topology.dp_size)]
        reserved = [0] * len(rows)
        for active in (True, False):
            for name, req in self._requests.items():
                if req.active != active:
                    continue
                dp = req.replica
                if len(rows[dp]) == self.max_batch_size:
                    continue
                if self.max_cache_tokens is not None and reserved[dp] + req.reservation > self.max_cache_tokens:
                    continue
                rows[dp].append((name, req))
                reserved[dp] += req.reservation
        return rows

    def _dispatch(self, rows):
        # Fixed-size tensor control plane. Only new admissions transmit prompt data.
        device = self.context.device
        header = torch.zeros((len(rows), self.max_batch_size, 5), dtype=torch.long)
        prompts = []
        offset = 0
        for dp, row in enumerate(rows):
            for slot, (_, req) in enumerate(row):
                header[dp, slot, 0] = req.serial
                if not req.active:
                    bits = struct.unpack("q", struct.pack("d", req.temperature))[0]
                    length = req.prompt.numel()
                    header[dp, slot, 1:] = torch.tensor([offset, length, bits, req.seed])
                    prompts.append(req.prompt)
                    offset += length
                    req.active = True
        distributed = self.topology.world_size > 1
        if distributed:
            control = header.to(device)
            dist.broadcast(control, src=0)
            if self.topology.rank:
                header = control.cpu()
                offset = int(header[:, :, 2].sum())
        if offset:
            payload = (
                torch.cat(prompts).to(device) if prompts else torch.empty(offset, dtype=torch.long, device=device)
            )
            if distributed:
                dist.broadcast(payload, src=0)

        slots = {}
        arrivals = {}
        for slot, (serial, start, length, bits, seed) in enumerate(header[self.topology.dp_rank].tolist()):
            if serial:
                slots[serial] = slot
            if length:
                temperature = struct.unpack("d", struct.pack("q", bits))[0]
                arrivals.setdefault((length, temperature), []).append((serial, start, seed))
        self._batches = [batch for batch in self._batches if batch.retain(slots)]
        for (length, temperature), group in arrivals.items():
            ids = torch.stack([payload[start : start + length] for _, start, _ in group])
            generators = None
            if temperature and self.topology.rank == self.context.sampling_rank:
                generators = [torch.Generator(device=device).manual_seed(seed) for _, _, seed in group]
            self._batches.append(_Batch([serial for serial, _, _ in group], ids, temperature, generators))
        return slots

    @torch.inference_mode()
    def step(self):
        """Collectively advance active requests by one token, including new arrivals."""
        rows = self._admit()
        slots = self._dispatch(rows)
        tokens = torch.zeros((len(rows), self.max_batch_size), device=self.context.device, dtype=torch.long)
        for batch in self._batches:
            logits, batch.cache = self.engine.local_forward(batch.ids, cache=batch.cache)
            batch.ids = self.engine.sample(
                logits,
                batch_size=len(batch.serials),
                temperature=batch.temperature,
                generators=batch.generators,
            )
            if self.topology.rank == self.context.sampling_rank:
                for i, serial in enumerate(batch.serials):
                    tokens[self.topology.dp_rank, slots[serial]] = batch.ids[i, 0]
        if self.topology.world_size > 1:
            dist.reduce(tokens, dst=0, op=dist.ReduceOp.SUM)
        if self.topology.rank:
            return {}
        result = {}
        for row, sampled in zip(rows, tokens.tolist()):
            for (name, req), token in zip(row, sampled):
                result[name] = token
                req.remaining -= 1
                if not req.remaining or token == req.eos:
                    del self._requests[name]
        return result
