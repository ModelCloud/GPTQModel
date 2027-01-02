# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.roberta.configuration_roberta import RobertaConfig


class LxmertConfig(RobertaConfig):
    model_type = "lxmert"

    def __init__(self, l_layers=9, r_layers=5, x_layers=5, visual_feat_dim=2048, visual_pos_dim=4,
                 num_qa_labels=3129, num_object_labels=1600, num_attr_labels=400, task_obj_predict=True,
                 task_qa=True, visual_obj_loss=True, visual_attr_loss=True, visual_feat_loss=True, **kwargs):
        kwargs.update(num_hidden_layers=l_layers)
        kwargs.setdefault("layer_norm_eps", 1e-12)
        kwargs.setdefault("pad_token_id", 0)
        kwargs.setdefault("type_vocab_size", 2)
        super().__init__(**kwargs)
        self.l_layers = l_layers
        self.r_layers = r_layers
        self.x_layers = x_layers
        self.visual_feat_dim = visual_feat_dim
        self.visual_pos_dim = visual_pos_dim
        self.num_qa_labels = num_qa_labels
        self.num_object_labels = num_object_labels
        self.num_attr_labels = num_attr_labels
        self.task_obj_predict = task_obj_predict
        self.task_qa = task_qa
        self.visual_obj_loss = visual_obj_loss
        self.visual_attr_loss = visual_attr_loss
        self.visual_feat_loss = visual_feat_loss
