# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small local vocabulary for model tests that supply token IDs directly."""

from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import CONTROL, NORMAL, UNKNOWN, ModelProto


def write_test_piece_model(path):
    model = ModelProto()
    model.normalizer_spec.name = "identity"
    model.pieces.add(piece="<unk>", type=UNKNOWN)
    model.pieces.add(piece="<s>", type=CONTROL)
    model.pieces.add(piece="</s>", type=CONTROL)
    for char in "▁abcdefghijklmnopqrstuvwxyz.!?":
        model.pieces.add(piece=char, score=-1.0, type=NORMAL)
    path.write_bytes(model.SerializeToString())
    return path
