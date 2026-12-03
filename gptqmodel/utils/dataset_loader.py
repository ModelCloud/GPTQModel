# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal calibration loaders for GPT-QModel's optional binary formats."""

from functools import partial

from datashoal import hf_compat


def _parquet_rows(path):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as shard:
        for batch in shard.iter_batches():
            yield from batch.to_pylist()


load_dataset = partial(hf_compat.load_dataset, readers={".parquet": _parquet_rows})


def _arrow_token_rows(path):
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as source:
        for batch in pa.ipc.open_stream(source):
            yield from batch.select(["input_ids"]).to_pylist()


def load_calibration_documents(corpus, split, count):
    rows = hf_compat.load_dataset(corpus, split=split, streaming=True, readers={".arrow": _arrow_token_rows})
    selected = list(rows.take(count))
    if len(selected) < count:
        raise ValueError(f"{split} holds {len(selected)} sequences, {count} requested")
    return selected
