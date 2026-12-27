# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch-only inference for decoders with one tuple of recurrent tensors per layer."""

from torch import nn

from .dimensions import StandaloneConfigBoundary
from .dispatch import DEFAULT_PREFIX_STATE_BYTES, ContinuousBatcher, ContinuousDispatch
from .outputs import DecoderOutput


class _RecurrentCache:
    def __init__(self):
        self.layers = {}
        self.length = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.layers.get((layer_idx, state_idx))

    def update_recurrent_state(self, value, layer_idx, state_idx=0):
        self.layers[layer_idx, state_idx] = value


class RecurrentDecoder(nn.Module, metaclass=StandaloneConfigBoundary):
    """Store the state of each recurrent layer on its owning request. Blocks return hidden and next state."""

    layer_windows = None

    @property
    def calibration_decoder(self):
        return self

    def initialize_runtime_buffers(self, device):
        """No per-device buffers by default."""

    def allows_nonfinite_dense(self, name, value):
        return False

    @property
    def device(self):
        return self.get_input_embeddings().weight.device

    @property
    def dtype(self):
        return self.get_input_embeddings().weight.dtype

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        # The recurrence advances once per supplied token, including padding, matching the published decoder.
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3 or not hidden.size(1) or hidden.size(2) != self.get_input_embeddings().embedding_dim:
            raise ValueError("Expected nonempty [batch, sequence, hidden] embeddings")
        if use_cache and cache is None:
            cache = _RecurrentCache()
        for i, block in enumerate(self.get_blocks()):
            state = None
            if cache is not None and cache.get_seq_length():
                state = tuple(cache.get_recurrent_state(i, j) for j in range(self.states_per_layer))
            hidden, next_state = block(hidden, state=state)[:2]
            if cache is not None:
                for j, value in enumerate(next_state):
                    cache.update_recurrent_state(value, i, j)
        if isinstance(cache, _RecurrentCache):
            cache.length += hidden.size(1)
        return DecoderOutput(self.project_logits(hidden), cache)

    def continuous_dispatch(
        self, *, page_size=16, max_batch_size=8, max_prefix_pages=256, max_prefix_state_bytes=DEFAULT_PREFIX_STATE_BYTES,
    ):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.dtype,
            vocab_size=self.get_input_embeddings().num_embeddings,
            layer_count=len(self.layer_windows) if self.layer_windows is not None else len(self.get_blocks()),
            model_masks=True,
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
            max_prefix_state_bytes=max_prefix_state_bytes,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
