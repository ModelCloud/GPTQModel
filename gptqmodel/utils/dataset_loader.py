# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal sources for GPT-QModel calibration and evaluation."""

import gzip
import json
import re
from collections.abc import Mapping
from itertools import islice
from pathlib import Path

from datashoal import hf_compat, load


def _file_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    elif path.name.endswith((".json", ".json.gz")):
        # C4 stores newline-delimited objects with a .json.gz suffix.
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for char in iter(lambda: stream.read(1), ""):
                if not char.isspace():
                    break
            else:
                return
            stream.seek(0)
            if char == "[":
                for row in json.load(stream):
                    if not isinstance(row, dict):
                        raise ValueError(f"Expected JSON records in {path}")
                    yield row
                return
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"Expected a JSON object per line in {path}")
                    yield row
    else:
        yield from load(path, type="dataset")


def load_dataset(path, name=None, *, split=None, data_files=None, streaming=False, revision="main",
                 local_only=True, token=None):
    """Load a Hub split, explicit shards, or local calibration Parquet files."""
    if not isinstance(local_only, bool):
        raise TypeError("local_only must be a boolean")
    source = Path(path)
    prefix = re.fullmatch(r"([^\[]+)\[:(\d+)(%?)\]", split or "")
    selected = prefix[1] if prefix else split
    permitted = not local_only
    if source.is_dir() and data_files is None:
        directory = source / name if name else source
        if selected is None:
            raise ValueError("Specify a split for a local calibration directory")
        data_files = sorted(directory.glob(f"{selected}*.parquet"))
        if not data_files and name and selected == "train":
            named_file = source / f"{name.lower()}.parquet"
            if named_file.is_file():
                data_files = [named_file]
        if not data_files:
            raise FileNotFoundError(f"No {selected} Parquet shards in {directory}")
    if split is None and data_files is not None and not isinstance(data_files, Mapping):
        data_files = {"train": data_files}
    if data_files is None and not source.is_file():
        if selected is None:
            return hf_compat.load_dataset(path, name, streaming=streaming, revision=revision,
                                          token=token, local_only=local_only)
        rows = load(path, type="dataset", config=name or "default", split=selected, revision=revision,
                    download=permitted, token=token)
    else:
        if isinstance(data_files, Mapping):
            if selected is None:
                cls = hf_compat.IterableDatasetDict if streaming else hf_compat.DatasetDict
                return cls((key, load_dataset(path, name, split=key, data_files=files, streaming=streaming,
                                              revision=revision, token=token, local_only=local_only))
                           for key, files in data_files.items())
            data_files = data_files[selected]
        files = data_files if data_files is not None else source
        files = [files] if isinstance(files, (str, Path)) else list(files)
        remote = not (source.exists() or path in ("json", "parquet", "csv", "text"))

        def records():
            for filename in files:
                shard = Path(filename)
                if remote:
                    shard = Path(hf_compat.hf_hub_download(
                        path, str(filename), repo_type="dataset", revision=revision, token=token,
                        local_files_only=local_only,
                    ))
                yield from _file_rows(shard)

        rows = hf_compat.IterableDataset(records)
    if prefix:
        count = int(prefix[2])
        if prefix[3]:
            materialized = list(rows)
            count = round(len(materialized) * count / 100)
            rows = materialized
        source_rows = rows
        rows = hf_compat.IterableDataset(lambda: islice(source_rows, count))
    return hf_compat.IterableDataset(lambda: iter(rows)) if streaming else hf_compat.Dataset(rows)


def load_calibration_documents(corpus, split, count):
    root = Path(corpus)
    path = root / f"{split}.jsonl"
    if path.is_file():
        rows = load(path, type="dataset")
    else:
        # Reuse existing paper runs stored as Arrow IPC streams.
        import pyarrow as pa

        def records():
            directory = root / split
            state = json.loads((directory / "state.json").read_text())
            for shard in state["_data_files"]:
                with pa.memory_map(str(directory / shard["filename"]), "r") as source:
                    for batch in pa.ipc.open_stream(source):
                        yield from batch.select(["input_ids"]).to_pylist()
        rows = records()
    selected = list(islice(rows, count))
    if len(selected) < count:
        raise ValueError(f"{split} holds {len(selected)} sequences, {count} requested")
    return selected
