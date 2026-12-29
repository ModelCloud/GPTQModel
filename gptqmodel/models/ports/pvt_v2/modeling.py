# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from ..model_entry import TypedModelBase
from ..runtime import SequenceClassifierOutput, can_return_tuple
from ..segformer.modeling import SegformerEncoder
from .checkpoint import normalize_checkpoint_state
from .configuration import PvtV2Config


class PvtV2ForImageClassification(TypedModelBase):
    config_class = PvtV2Config
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _no_split_modules = ["SegformerLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.encoder = SegformerEncoder(config)
        self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.stages[0].patch_embedding

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=False, **kwargs):
        if labels is not None:
            raise ValueError("PVTv2 supports classification inference and activation calibration")
        if pixel_values.ndim != 4 or not pixel_values.numel():
            raise ValueError("PVTv2 requires a nonempty BCHW image batch")
        features = self.encoder(pixel_values)
        return SequenceClassifierOutput(
            logits=self.classifier(features[-1].mean(dim=(-2, -1))),
            hidden_states=features if output_hidden_states else None,
        )
