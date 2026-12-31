# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Mixed-modality calibration rows must keep per-batch capture lists parallel.

Issue #6355: the first-layer capture hook appended ``attention_mask`` and
``layer_input_kwargs`` for every calibration batch, but appended
``position_ids`` only when the decoder layer received one. A calibration set
that mixes vision rows with a text-only row therefore produced a
``position_ids`` list shorter than ``layer_inputs``. Replay indexes it with
the batch index, so later batches either consumed another batch's positions
or crashed at layer 0:

    File "gptqmodel/looper/forward_executor.py", line 482, in run_single
        pos = position_ids[batch_idx]
    IndexError: list index out of range

In transformers 5.23 ``Qwen3VLTextModel`` hands a decoder layer a 3-D mRoPE
``position_ids`` (so the layer receives ``None``; the rotary embeddings carry
the positions) for a vision row, and the first row of the 4-row ``arange``
fallback for a text-only row. The tests below model exactly that split at the
capture hook, then replay through the real ``ForwardExecutor.run_single``.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from module_tree.looper_doubles import ProcessorDouble
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.forward_executor import ForwardExecutor
from gptqmodel.looper.stage_inputs_capture import StageInputsCapture
from gptqmodel.utils.load_policy import PlacementConfig


SEQ = 6
VOCAB = 16


class _DecoderLayer(nn.Module):
    """First decoder layer; capture aborts in its pre-hook before it executes."""

    def forward(self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
        raise AssertionError("capture must abort before the decoder layer runs")


class _MixedModalityModel(nn.Module):
    """Emit the per-row decoder-layer call shape of Qwen3-VL.

    A vision row reaches the layer with ``position_ids=None`` (the mRoPE ids
    are already folded into ``position_embeddings``). A text-only row reaches
    it with the text-model-derived contiguous ids.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 4)
        self.layers = nn.ModuleList([_DecoderLayer()])

    def forward(
        self,
        input_ids,
        attention_mask=None,
        pixel_values=None,
        use_cache=False,
        **kwargs,
    ):
        del use_cache, kwargs
        hidden = self.embed(input_ids)
        if pixel_values is not None:
            self.layers[0](
                hidden,
                attention_mask=attention_mask,
                position_ids=None,
            )
        else:
            position_ids = torch.arange(hidden.shape[1]).unsqueeze(0)
            self.layers[0](
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        return hidden


def _example(kind: str):
    """One single-row calibration batch: ``image`` or ``text``."""

    input_ids = torch.arange(1, SEQ + 1).unsqueeze(0)
    example = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }
    if kind == "image":
        example["pixel_values"] = torch.zeros(4, 8)
    return example


class _CaptureQModel:
    """The ``BaseQModel`` surface ``StageInputsCapture.cache_inputs`` touches."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.quantize_config = SimpleNamespace(
            placement=PlacementConfig(device=torch.device("cpu"), compute_device_filter=None),
            offload=OffloadConfig(enabled=False),
        )
        self.checkpoint_source = None
        self.ATTN_MASKS_REQUIRED_FOR_INPUT = False
        self.quant_region_timer = None
        self.write_shared_kv_cache = False

    def get_modules_with_direct_meta_tensors(self, model):
        del model
        return []

    def get_base_modules(self, model):
        del model
        return []

    def get_input_embeddings(self):
        return None

    def get_input_embeddings_name(self):
        return None

    def shell_module_materialize(self, target_submodule, **kwargs):
        del kwargs
        return target_submodule

    def shell_direct_meta_materialize(self, **kwargs):
        del kwargs
        return None

    def prepare_input_capture_layer(self, layer, **kwargs):
        del kwargs
        return layer

    def _active_auto_module_decoder_config(self):
        return None

    def pre_quantize_generate_hook_start(self):
        return None

    def pre_quantize_generate_hook_end(self):
        return None

    def move_input_capture_example(self, example, data_device):
        del data_device
        return example

    def begin_input_capture_example(self, example, batch_device):
        del example, batch_device

    def end_input_capture_example(self):
        return None

    def capture_first_layer_positional_inputs(self, args, kwargs, batch_device):
        del kwargs, batch_device
        return [args[0]]

    def capture_first_layer_input_kwargs(
        self,
        args,
        kwargs,
        batch_device,
        layer_input_kwargs,
    ):
        del args, kwargs, batch_device
        return layer_input_kwargs

    def run_input_capture(self, example, use_cache, data_device):
        del data_device
        return self.model(**example, use_cache=use_cache)


class _Looper:
    def __init__(self, model: nn.Module) -> None:
        self.gptq_model = _CaptureQModel(model)

    def _batch_row_count(self, batch_inputs):
        return int(batch_inputs[0].shape[0])


def _capture(kinds):
    model = _MixedModalityModel()
    cache = StageInputsCapture(_Looper(model)).cache_inputs(
        layers=[model.layers[0]],
        calibration_data=[_example(kind) for kind in kinds],
        use_cache=False,
    )
    return cache


class _RecordingReplayLayer(nn.Module):
    """Record the ``position_ids`` each replayed batch is called with."""

    def __init__(self) -> None:
        super().__init__()
        self.received = []

    def forward(self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
        del attention_mask, kwargs
        self.received.append(position_ids)
        return hidden_states


class _ReplayLooper:
    """Minimal ``ModuleLooper`` surface used by ``ForwardExecutor.run_single``."""

    def __init__(self, num_batches: int) -> None:
        self.gptq_model = SimpleNamespace(
            quantize_config=SimpleNamespace(
                placement=PlacementConfig(compute_device_filter=None),
            ),
            write_shared_kv_cache=False,
        )
        self.moe_routing_override = None
        self.moe_routing_bypass = False
        self.support_batch_quantize = False
        self._num_batches = num_batches
        self.gptq_model.prepare_layer_replay_kwargs = (
            lambda **kwargs: kwargs["additional_inputs"]
        )
        self.gptq_model.prepare_layer_replay_keep_mask = (
            lambda **kwargs: kwargs["keep_mask"]
        )

    def _resolve_batch_total(self, raw_count, fallback_sequence):
        del raw_count, fallback_sequence
        return self._num_batches

    def _collect_row_counts(self, layer_inputs):
        return [int(batch[0].shape[0]) for batch in layer_inputs]

    def _batch_row_count(self, batch_inputs):
        return int(batch_inputs[0].shape[0])

    def _set_processor_mask(self, processor, mask, padding_mask=None):
        del processor, mask, padding_mask


class _Processor(ProcessorDouble):
    def __init__(self, num_batches: int) -> None:
        self.num_batches = num_batches

    def _set_current_batch_index(self, index):
        del index


def _replay(cache):
    module = _RecordingReplayLayer()
    executor = ForwardExecutor(_ReplayLooper(len(cache.layer_inputs)))
    executor.run_single(
        module=module,
        processor=_Processor(len(cache.layer_inputs)),
        layer_inputs=cache.layer_inputs,
        layer_input_kwargs=cache.layer_input_kwargs,
        position_ids=cache.position_ids,
        attention_masks=cache.attention_masks,
        cur_layer_device=torch.device("cpu"),
        is_lm_head_module=False,
        shared_kv_cache_dict={},
        layer_index=0,
        need_outputs=True,
        reuse_kv=False,
    )
    return module.received


def test_mixed_rows_replay_without_index_error():
    """A text-only row between vision rows must not shorten the capture lists.

    At origin/main capture stores one ``position_ids`` entry for three batches
    and replay raises ``IndexError`` on batch 1.
    """

    cache = _capture(["image", "image", "text"])

    # At origin/main this replay raises IndexError on batch 1 because capture
    # only stored the text row's single entry.
    received = _replay(cache)

    assert len(cache.layer_inputs) == 3
    assert len(cache.position_ids) == len(cache.layer_inputs), (
        "position_ids must stay parallel to layer_inputs so replay can index "
        "it with the batch index"
    )
    assert len(received) == 3


def test_text_only_row_replays_with_model_derived_position_ids():
    """The text row's slot carries its own contiguous ids, not zeros/shifted ids."""

    cache = _capture(["image", "image", "text"])

    assert cache.position_ids[0] is None
    assert cache.position_ids[1] is None
    text_position_ids = cache.position_ids[2]
    assert text_position_ids is not None
    assert text_position_ids.dtype == torch.long
    assert text_position_ids.tolist() == [list(range(SEQ))]

    received = _replay(cache)
    # Vision rows had no explicit ids during capture, so replay omits the
    # kwarg and the layer takes the same default it took then. It must not
    # borrow the text row's ids or fill in zeros.
    assert received[0] is None
    assert received[1] is None
    torch.testing.assert_close(received[2], text_position_ids)


def test_all_multimodal_rows_are_unchanged():
    """An all-vision set still captures/replays no explicit position ids."""

    cache = _capture(["image", "image", "image"])

    assert len(cache.position_ids) == 3
    assert all(entry is None for entry in cache.position_ids)
    assert _replay(cache) == [None, None, None]


def test_replay_routes_each_slot_to_its_own_batch():
    """An aligned list with holes must not collapse onto earlier batches."""

    first = torch.tensor([[3, 4, 5]])
    third = torch.tensor([[7, 8, 9]])
    cache = _capture(["image", "image", "text"])
    cache.position_ids = [None, first, third]

    received = _replay(cache)

    assert received[0] is None
    torch.testing.assert_close(received[1], first)
    torch.testing.assert_close(received[2], third)
