# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from pathlib import Path

import torch

from gptqmodel.utils.safe import safetensors_load_file, safetensors_save_file


_GROUPED = {
    "attention.query": "attention.self.q",
    "attention.key": "attention.self.k",
    "attention.value": "attention.self.v",
    "intermediate.conv1d": "intermediate.up",
    "output.conv1d": "output.down",
}


def split_projections(state):
    for name, tensor in state.items():
        name = name.replace(".word_embeddings.", ".token_embedding.").replace("encoder.layers.", "encoder.layer.")
        name = name.replace(".post_attention.layernorm.", ".attention.output.LayerNorm.")
        name = name.replace(".output.layernorm.", ".output.LayerNorm.")
        module, _, leaf = name.rpartition(".")
        for source, target in _GROUPED.items() | {("post_attention.conv1d", "attention.output.out")}:
            if not module.endswith("." + source):
                continue
            groups = 1 if source == "post_attention.conv1d" else 4
            if leaf == "weight" and tensor.ndim == 3 and tensor.size(-1) == 1:
                tensor = tensor.squeeze(-1)
            elif leaf != "bias" or tensor.ndim != 1:
                raise ValueError(f"Invalid pointwise kernel or bias: {name}")
            if tensor.size(0) % groups:
                raise ValueError(f"Invalid grouped output width: {name}")
            prefix = module.removesuffix(source) + target
            for i, part in enumerate(tensor.chunk(groups, dim=0)):
                path = prefix if groups == 1 else f"{prefix}.{i}"
                yield f"{path}.{leaf}", part
            break
        else:
            yield name, tensor


def prepare_squeezebert(source, destination):
    """Import one unsharded SqueezeBERT safetensors checkpoint into a new directory."""
    from .modeling import (
        SqueezeBertConfig,
        SqueezeBertForMaskedLM,
        SqueezeBertForQuestionAnswering,
        SqueezeBertForSequenceClassification,
        SqueezeBertForTokenClassification,
        SqueezeBertModel,
    )

    source, destination = Path(source), Path(destination)
    config = SqueezeBertConfig.load(str(source), local_files_only=True)
    models = {cls.__name__: cls for cls in (
        SqueezeBertModel, SqueezeBertForMaskedLM, SqueezeBertForSequenceClassification, SqueezeBertForTokenClassification,
        SqueezeBertForQuestionAnswering,
    )}
    weights = safetensors_load_file(source / "model.safetensors")
    # The original pretraining release carries both MLM and sentence-pair
    # parameters but does not declare an architecture.
    pretraining = not config.architectures and "cls.predictions.decoder.weight" in weights and {
        "cls.seq_relationship.weight", "cls.seq_relationship.bias",
    } <= weights.keys()
    if pretraining:
        config.architectures = ["SqueezeBertForMaskedLM"]
        del weights["cls.seq_relationship.weight"], weights["cls.seq_relationship.bias"]
    if not config.architectures or len(config.architectures) != 1 or config.architectures[0] not in models:
        raise ValueError(f"Unsupported SqueezeBERT architecture: {config.architectures}")
    with torch.device("meta"):
        model = models[config.architectures[0]](config)
    if "cls.predictions.bias" in weights and "cls.predictions.decoder.bias" in weights:
        if not torch.equal(weights.pop("cls.predictions.bias"), weights["cls.predictions.decoder.bias"]):
            raise ValueError("Conflicting SqueezeBERT decoder biases")
    converted = {}
    for key, tensor in split_projections(weights):
        if key.startswith("cls.predictions."):
            key = "lm_head." + key.removeprefix("cls.predictions.").removeprefix("transform.")
            if key == "lm_head.bias":
                key = "lm_head.decoder.bias"
        if key in converted:
            raise ValueError(f"Duplicate target tensor: {key}")
        converted[key] = tensor
    validation = converted.copy()
    if isinstance(model, SqueezeBertForMaskedLM) and config.tie_word_embeddings:
        output = "lm_head.decoder.weight"
        tokens = "transformer.embeddings.token_embedding.weight"
        if output in converted and tokens in converted and not torch.equal(converted[output], converted[tokens]):
            raise ValueError("Conflicting tied SqueezeBERT vocabulary weights")
        if output in converted:
            validation[tokens] = converted[tokens] = converted.pop(output)
        elif tokens in converted:
            validation[output] = converted[tokens]
    model.load_state_dict(validation, strict=True, assign=True)
    destination.mkdir(parents=True)
    safetensors_save_file(converted, destination / "model.safetensors")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, destination / name)
    if pretraining:
        path = destination / "config.json"
        payload = json.loads(path.read_text())
        payload["architectures"] = config.architectures
        path.write_text(json.dumps(payload, indent=2) + "\n")
    return destination
