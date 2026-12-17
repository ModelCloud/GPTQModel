# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Extract the quantizable decoder from a local MusicGen, MusicGen Melody or Moshi release."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from gptqmodel.models.ports.moshi import MoshiConfig, MoshiForCausalLM
from gptqmodel.models.definitions.moshi import MoshiQModel
from gptqmodel.models.ports.musicgen import (
    MusicgenDecoderConfig,
    MusicgenForCausalLM,
    MusicgenMelodyDecoderConfig,
    MusicgenMelodyForCausalLM,
)
from gptqmodel.utils.safe import safetensors_save_file as save_file
from gptqmodel.weight_loader.reader import CheckpointIndex
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_ARCHITECTURES = {
    "musicgen": (MusicgenDecoderConfig, MusicgenForCausalLM),
    "musicgen_melody": (MusicgenMelodyDecoderConfig, MusicgenMelodyForCausalLM),
    "moshi": (MoshiConfig, MoshiForCausalLM),
}


def extract(source: Path, destination: Path):
    if destination.exists():
        raise FileExistsError(destination)
    metadata = json.loads((source / "config.json").read_text())
    family = metadata["model_type"]
    if family not in _ARCHITECTURES:
        raise ValueError(f"Unsupported composite audio model {family!r}")
    config_cls, model_cls = _ARCHITECTURES[family]
    settings = dict(metadata if family == "moshi" else metadata["decoder"])
    settings["architectures"] = [model_cls.__name__]
    config = config_cls.from_dict(settings)
    with torch.device("meta"):
        expected = model_cls(config).state_dict()
    files = [source / "model.safetensors"]
    if not files[0].is_file():
        shard_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
        shards = sorted({file for key, file in shard_map.items() if key.startswith("decoder.")})
        if any(Path(file).name != file for file in shards):
            raise ValueError("Unexpected shard filename in checkpoint index.")
        files = [source / name for name in shards]
    index = CheckpointIndex([str(file) for file in files])
    refs = {}
    for key, ref in index.refs.items():
        if not key.startswith("decoder."):
            continue
        name = key.removeprefix("decoder.")
        if family == "moshi":
            # Moshi publishes fused ``fc1``/``fc2`` projections, while the
            # generic checkpoint leaf table spells ``fc1`` as ``up``.
            name = MoshiQModel.checkpoint_key_for_load(name)
        refs[canonicalize_checkpoint_key(name)] = ref
    # Historical MusicGen releases persisted this fixed sinusoidal table. The
    # independent decoder computes it exactly for each requested position.
    if family != "moshi":
        refs.pop("model.decoder.embed_positions.weights", None)
    if refs.keys() != expected.keys():
        raise ValueError(f"Decoder schema differs: missing {sorted(expected.keys() - refs.keys())}, "
                         f"unexpected {sorted(refs.keys() - expected.keys())}")
    for name, ref in refs.items():
        if ref.shape != tuple(expected[name].shape):
            raise ValueError(f"Invalid shape for {name}: expected {tuple(expected[name].shape)}, found {ref.shape}")
    # Plan shards by validated tensor spans before materializing their views.
    groups = []
    batch = []
    size = 0
    for ref in refs.values():
        if batch and size + ref.wire.nbytes > 256 * 1024**2:
            groups.append(batch)
            batch = []
            size = 0
        batch.append(ref)
        size += ref.wire.nbytes
    groups.append(batch)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "decoder"
        output.mkdir()
        config.save_pretrained(output)
        mapping = {}
        for i, group in enumerate(groups, start=1):
            file = "model.safetensors" if len(groups) == 1 else f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            tensors = {
                ref.name.removeprefix("decoder."): tensor
                for ref, tensor in index.load(ref.name for ref in group)
            }
            save_file(tensors, output / file, metadata={"format": "pt"})
            mapping.update(dict.fromkeys(tensors, file))
            del tensors
        if len(groups) > 1:
            total = sum(ref.wire.nbytes for ref in refs.values())
            (output / "model.safetensors.index.json").write_text(json.dumps(
                {"metadata": {"total_size": total}, "weight_map": mapping}, indent=2
            ) + "\n")
        if family == "moshi":
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, output / name)
        output.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded composite checkpoint directory")
    parser.add_argument("destination", type=Path, help="New standalone decoder checkpoint directory")
    args = parser.parse_args()
    extract(args.source, args.destination)
