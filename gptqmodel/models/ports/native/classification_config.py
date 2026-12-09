# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers.configuration_utils import PreTrainedConfig


class DefaultClassifierDropoutConfig(PreTrainedConfig):
    """Use the historical 0.1 dropout for missing, null, and zero checkpoint values."""

    classifier_dropout: float | int | None = 0.1

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        if "classifier_dropout" in kwargs:
            config_dict = {**config_dict, "classifier_dropout": kwargs.pop("classifier_dropout")}
        return super().from_dict(config_dict, **kwargs)

    def __post_init__(self, **kwargs):
        self.classifier_dropout = self.classifier_dropout or 0.1
        super().__post_init__(**kwargs)


class TokenClassificationConfig(PreTrainedConfig):
    """Resolve checkpoint defaults shared by native token classification heads."""

    classifier_dropout: float | int | None = None
    token_classification_bias: bool = True

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Transformers normally applies keyword overrides after __post_init__.
        # Resolve the two dependent fields together during config construction.
        overrides = {}
        if "classifier_dropout" in kwargs:
            overrides["classifier_dropout"] = kwargs.pop("classifier_dropout")
        if "hidden_dropout" in kwargs and ("hidden_dropout" in config_dict or hasattr(cls, "hidden_dropout")):
            overrides["hidden_dropout"] = kwargs.pop("hidden_dropout")
        return super().from_dict({**config_dict, **overrides}, **kwargs)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.classifier_dropout is None:
            hidden_dropout = getattr(self, "hidden_dropout", None)
            self.classifier_dropout = 0.1 if hidden_dropout is None else hidden_dropout
