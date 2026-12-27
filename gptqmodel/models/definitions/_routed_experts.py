# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released routed-expert leaf spellings shared by definition boundaries."""

from typing import Iterable, Tuple


W1W3W2_TO_CANONICAL: Tuple[Tuple[str, str], ...] = (
    (".w1.", ".gate."),
    (".w3.", ".up."),
    (".w2.", ".down."),
)

CANONICAL_TO_W1W3W2: Tuple[Tuple[str, str], ...] = tuple(
    (runtime, released) for released, runtime in W1W3W2_TO_CANONICAL
)


def routed_expert_key(
    name: str,
    mapping: Iterable[Tuple[str, str]],
    *,
    container: str = "block_sparse_moe",
) -> str:
    """Rename routed-expert leaves only; dense and shared MLPs keep their names."""
    if f".{container}.experts." not in name:
        return name
    for source, target in mapping:
        name = name.replace(source, target)
    return name
