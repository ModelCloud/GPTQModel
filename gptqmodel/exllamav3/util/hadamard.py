from __future__ import annotations

import glob
import math
import os
import threading
from functools import lru_cache

import torch

from ..ext import exllamav3_ext as ext


_hadamard_lock = threading.RLock()
# Process-lifetime read-only cache keyed by (n, normalized_device, dtype, scale).
# Bounded in practice by the fixed set of model/tile Hadamard dimensions per
# active device, dtype, and scale. Intentionally does not use LRU eviction:
# cached CUDA tensors are shared across concurrent worker streams after one-time
# creating-stream synchronization, so evicting a tensor while a peer CUDA stream
# still holds an unsynchronized view/in-flight kernel would violate
# stream-lifetime safety.
_hadamard_dt_cache: dict[tuple[int, torch.device, torch.dtype, float], torch.Tensor] = {}
had_dict: dict[int, torch.Tensor] = {}
primes: set[int] = set()
prime_limit = 1

def load_constants():
    global had_dict

    module_dir = os.path.dirname(os.path.abspath(__file__))
    had_dir = os.path.join(module_dir, "hadamard_data")
    file_pattern = os.path.join(had_dir, "hadamard_*.txt")
    files = glob.glob(file_pattern)
    had_dict = {}

    for file_path in files:
        with open(file_path, 'r') as file:
            lines = file.readlines()
            lines = [line.strip() for line in lines if line.strip()]
            dim = len(lines)
            assert all(len(line) == dim for line in lines), "Non-square matrix in " + file_path
            matrix = [[1 if char == '+' else -1 for char in line] for line in lines]
            tensor = torch.tensor(matrix, dtype = torch.float16)
            had_dict[dim] = tensor

def ensure_primes(limit: int):
    global prime_limit, primes

    if limit <= prime_limit:
        return

    # Rebuild the cache when the requested Hadamard order needs a larger prime range.
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[:2] = b"\x00\x00"
    max_factor = math.isqrt(limit)
    for candidate in range(2, max_factor + 1):
        if not sieve[candidate]:
            continue
        start = candidate * candidate
        sieve[start:limit + 1:candidate] = b"\x00" * (((limit - start) // candidate) + 1)

    primes = {value for value, is_prime in enumerate(sieve) if is_prime}
    prime_limit = limit

def sylvester(h: torch.Tensor):
    d = h.shape[0]
    assert d == h.shape[1], "h not square"
    s = torch.empty((d * 2, d * 2), dtype = h.dtype, device = h.device)
    s[:d, :d] = h
    s[:d, d:] = h
    s[d:, :d] = h
    s[d:, d:] = -h
    return s

def is_quadratic_residue(a: int, p: int):
    return pow(a, (p - 1) // 2, p) == 1

def paley_torch(n: int):
    h = torch.empty((n, n), dtype = torch.half)
    p = n - 1
    for i in range(p):
        for j in range(p):
            if i == j:
                h[i + 1][j + 1] = 1
            else:
                residue = (i - j) % p
                if is_quadratic_residue(residue, p):
                    h[i + 1][j + 1] = 1
                else:
                    h[i + 1][j + 1] = -1
    h[0, :] = 1
    h[:, 0] = -1
    h[0, 0] = 1
    return h

def paley(n: int):
    h = torch.empty((n, n), dtype = torch.half)
    ext.had_paley(h)
    # ref = paley_torch(n)
    # assert torch.all(h == ref)
    return h

def paley2_torch(n: int):
    h = torch.empty((n, n), dtype = torch.half)
    p = n // 2 - 1
    for i in range(n // 2):
        i0 = 2 * i + 0
        i1 = 2 * i + 1
        for j in range(n // 2):
            j0 = 2 * j + 0
            j1 = 2 * j + 1
            if j == i:
                h[i0, j0] = 1
                h[i0, j1] = -1
                h[i1, j0] = -1
                h[i1, j1] = -1
            else:
                residue = (i - j) % p
                if i == 0 or j == 0 or is_quadratic_residue(residue, p):
                    h[i0, j0] = 1
                    h[i0, j1] = 1
                    h[i1, j0] = 1
                    h[i1, j1] = -1
                else:
                    h[i0, j0] = -1
                    h[i0, j1] = -1
                    h[i1, j0] = -1
                    h[i1, j1] = 1
    return h

def paley2(n: int):
    h = torch.empty((n, n), dtype = torch.half)
    ext.had_paley2(h)
    # ref = paley2_torch(n)
    # assert torch.all(h == ref)
    return h

@lru_cache(maxsize = 100)
def _get_hadamard_unlocked(n: int):
    global had_dict

    if not had_dict:
        load_constants()

    if n in had_dict: return had_dict[n]

    # Sylvester's construction
    if n % 2 == 0:
        s = _get_hadamard_unlocked(n // 2)
        if s is not None:
            s = sylvester(s)
            return s

    if n % 4 == 0:
        ensure_primes(max(n - 1, (n // 2) - 1))

    # Paley construction
    if n % 4 == 0 and (n - 1) % 4 == 3 and (n - 1) in primes:
        return paley(n)

    # Other Paley construction
    if n % 4 == 0 and (n // 2) - 1 in primes:
        return paley2(n)

    return None


def get_hadamard(n: int):
    with _hadamard_lock:
        return _get_hadamard_unlocked(n)


def _normalize_cache_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def get_hadamard_dt(n: int, device: torch.device | str, dtype: torch.dtype, scale = 1.0):
    dev = _normalize_cache_device(device)
    key = (int(n), dev, dtype, float(scale))
    cached = _hadamard_dt_cache.get(key)
    if cached is not None:
        return cached
    with _hadamard_lock:
        cached = _hadamard_dt_cache.get(key)
        if cached is not None:
            return cached
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                had = _get_hadamard_unlocked(key[0]).to(device = dev, dtype = key[2], copy = True)
                had *= key[3]
                # Ensure H2D copy + scale finish on the creating stream before
                # publishing this shared read-only tensor to concurrent streams.
                torch.cuda.current_stream(had.device).synchronize()
        else:
            had = _get_hadamard_unlocked(key[0]).to(device = dev, dtype = key[2], copy = True)
            had *= key[3]
        _hadamard_dt_cache[key] = had
        return had
