# SPDX-License-Identifier: Apache-2.0
"""``ExllamaV3Linear`` serves 128-channel padded EXL3 storage at its logical shape."""
import pytest
import torch

from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear


def packed(outputs=640, inputs=128, bits=6, logical_outputs=576):
    scales = torch.ones(outputs, dtype=torch.float16)
    scales[logical_outputs:] = 0
    return {"trellis": torch.zeros((inputs // 16, outputs // 16, bits * 16), dtype=torch.int16),
                "suh": torch.ones(inputs, dtype=torch.float16), "svh": scales,
                "mcg": torch.tensor(0xCBAC1FED, dtype=torch.uint32).view(torch.int32)}


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_generic_wrapper_crops_padded_output_and_preserves_input_dtype(monkeypatch, dtype):
    # Independent Torch linear oracle. The padded inner sees all640 channels;
    # outer cropping preserves exactly the native576 output and input dtype.
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(640,128,generator=generator,dtype=torch.float16) * .01
    x = torch.randn(3,128,generator=generator).to(dtype)
    module = ExllamaV3Linear.from_tensors(in_features=128, out_features=576, name='kv_a', tensors=packed())
    assert module._stored_features() == (128,640)
    class Inner:
        def forward(self, actual, params, **kwargs):
            return actual @ weight.T

    class TorchInner:
        def forward(self, actual):
            return torch.nn.functional.linear(actual.half(), weight[:576]).to(actual.dtype)

    monkeypatch.setattr(module, '_ensure_inner', lambda: Inner())
    monkeypatch.setattr(module, '_ensure_torch_inner', lambda: TorchInner())
    actual = module(x)
    expected = torch.nn.functional.linear(x.half(),weight[:576]).to(dtype)
    assert actual.dtype == dtype and actual.shape == (3,576)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


@pytest.mark.parametrize('out_features', [500,641,768])
def test_generic_wrapper_rejects_storage_that_cannot_represent_logical_shape(out_features):
    module = ExllamaV3Linear.from_tensors(in_features=128,out_features=out_features,name='bad',tensors=packed())
    with pytest.raises(ValueError,match='logical dimensions'):
        module._stored_features()
