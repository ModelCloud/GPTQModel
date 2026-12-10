# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

def attention_schedule(config):
    """Resolve the source layers before constructing any checkpoint tensors."""
    depth = config.layers_hidden
    ratios = tuple(config.compress_ratios[:depth])
    kv_sources = set(config.kv_source_layer_ids)
    index_sources = set(config.index_source_layer_ids)
    selection = config.candidate_selection
    candidate_source = selection.source_layer_id
    if (
        len(ratios) != depth
        or any(ratio < 0 for ratio in ratios)
        or not kv_sources <= index_sources <= set(range(depth))
    ):
        raise ValueError("Invalid DeepSeek V4.1 attention schedule")
    if candidate_source is not None and (
        candidate_source not in kv_sources or selection.block_size < 1 or selection.topk_blocks < 1
    ):
        raise ValueError("Invalid DeepSeek V4.1 candidate index configuration")

    kv_source = index_source = None
    schedule = []
    for layer, ratio in enumerate(ratios):
        if not ratio:
            if layer in index_sources:
                raise ValueError(f"Sliding-window layer {layer} cannot be a V4.1 index source")
            schedule.append((ratio, None, None))
            continue
        if layer in kv_sources:
            kv_source = layer
        if layer in index_sources:
            index_source = layer
        if kv_source is None or index_source is None or index_source < kv_source or ratios[kv_source] != ratio:
            raise ValueError(f"No matching V4.1 KV and index source for layer {layer}")
        if candidate_source is not None and layer > candidate_source and ratios[candidate_source] != ratio:
            raise ValueError(f"V4.1 candidate and consumer ratios differ at layer {layer}")
        schedule.append((ratio, kv_source, index_source))
    return schedule
