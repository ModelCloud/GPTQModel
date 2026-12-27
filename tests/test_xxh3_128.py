# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.utils import _xxh3
from gptqmodel.utils._xxh3 import xxh3_128_file, xxh3_128_hexdigest


# Captured with python-xxhash before replacing the manifest checksum implementation.
@pytest.mark.parametrize(("size", "expected"), [
    (0, "99aa06d3014798d86001c324468d497f"),
    (1, "a6cd5e9392000f6ac44bdff4074eecdb"),
    (3, "e3b55f57945a17cf5f4299fc161c9cbb"),
    (4, "eb70bf5fc779e9e6a6111d53e80a3db5"),
    (8, "e1e4432a62217fe4cfd50c61c8bb98c1"),
    (9, "16c769d83e4aebce907931979dca3746"),
    (16, "72950631827607e2842812cc870dcae2"),
    (17, "685bc458b37d057fc06e233df7729217"),
    (32, "25e7c9b3424ceed2457d9566b6fcd697"),
    (33, "02175c3aabb00637e08d84951339de86"),
    (64, "9c6e140a465545e590c1971ddb04ce74"),
    (65, "ebedf05eeadc28f11aee64a1615de88f"),
    (96, "c57556e9ccb97efa6e53ab55b4f5558b"),
    (97, "9b09227e063da5a25b3284a61f91e97d"),
    (128, "14792fc3af88dc6c05321a0b64d67b41"),
    (129, "dd5e74ac6b45f54ebc30b63382b09a3b"),
    (159, "e34482de7831e5f6aea9455053a8845b"),
    (160, "4e95c1cd6dc7bb85c67fcd13c31b09f4"),
    (239, "9843ab31a06be0dffe21374628fcc539"),
    (240, "65b5be86da5540e7c92b68e16f83bbb6"),
    (241, "1da1cb61bcb8a2a102e8cd95421c6d02"),
    (256, "96c36c85d00e5bc544f5d90dacde463a"),
    (1023, "4325711b0ed4d742d3d91d80ac495685"),
    (1024, "d0ac1f7b93bf57b9e5d78bafa45b2aa5"),
    (1025, "2882ebca04ec915ce95c42288f28186e"),
    (65537, "0924e7a3a30e818770331d53d92bbc56"),
    (1048575, "10fb43d7606e20e4895179b331362d01"),
    (1048576, "53738d98098cabba6e0d7ac36b8c10ff"),
    (1048577, "3db0e7620b0d635947a84c196fd973df"),
    (1048639, "bdeec3f0ebd863d65bcde776122cd1b1"),
    (1049600, "f2bfabc711d0b7edc19c79b410e65e38"),
])
def test_manifest_hash(tmp_path, size, expected):
    payload = (bytes(range(251)) * ((size + 250) // 251))[:size]
    path = tmp_path / "batch.safetensors"
    path.write_bytes(payload)
    assert xxh3_128_file(path) == expected
    assert xxh3_128_hexdigest(payload) == expected


def test_large_hash_without_compiler(monkeypatch):
    monkeypatch.setattr(_xxh3, "_native_blocks", lambda: None)
    payload = (bytes(range(251)) * 262)[:65537]
    assert xxh3_128_hexdigest(payload) == "0924e7a3a30e818770331d53d92bbc56"
