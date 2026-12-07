# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
from textwrap import dedent


def test_awq_checkpoint_inference_without_transformers(tmp_path):
    subprocess.run([sys.executable, "-c", dedent("""
        import sys

        class BlockTransformers:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'transformers', 'gptqmodel'}:
                    raise AssertionError(f'unexpected dependency: {fullname}')

        sys.meta_path.insert(0, BlockTransformers())
        import torch
        from safetensors.torch import load_file, save_file
        from gptqmodel_torch.awq import dequantize_gemm, pack_awq
        from gptqmodel_torch.layout import is_transformers_conv1d

        layer = torch.nn.Linear(12, 16, bias=False)
        assert not is_transformers_conv1d(layer)
        x = torch.arange(24, dtype=torch.float32).view(2, 12)
        for bits in range(2, 9):
            limit = 1 << bits
            codes = torch.arange(192).reshape(12, 16) % limit
            zeros = torch.arange(48).reshape(3, 16) % limit
            scales = torch.arange(1, 49).reshape(3, 16).float() / 32
            qw, qz = pack_awq(codes, zeros, bits)
            save_file(dict(qweight=qw, qzeros=qz, scales=scales), sys.argv[1])
            state = load_file(sys.argv[1])
            decoded = dequantize_gemm(**state, bits=bits, group_size=4)
            dense = (codes - zeros.repeat_interleave(4, 0)) * scales.repeat_interleave(4, 0)
            torch.testing.assert_close(x @ decoded, x @ dense, atol=0, rtol=0)
    """), str(tmp_path / "layer.safetensors")], check=True)


def test_dense_weight_quantization_and_packed_reload_without_transformers(tmp_path):
    # Each side starts in its own interpreter, including the import blocker.
    imports = dedent("""
        import sys

        class BlockModelFrameworks:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'transformers', 'gptqmodel'}:
                    raise AssertionError(f'unexpected dependency: {fullname}')

        sys.meta_path.insert(0, BlockModelFrameworks())
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        torch.manual_seed(23)
        layer = torch.nn.Linear(12, 16)
        path = sys.argv[1]
    """)
    quantize = dedent("""
        from gptqmodel_torch.awq_quantize import quantize_awq_weight
        for bits in range(2, 9):
            packed = quantize_awq_weight(layer.weight, bits=bits, group_size=4)
            save_file({**packed, 'bias': layer.bias.detach()}, f'{path}/{bits}.safetensors',
                      metadata={'bits': str(bits), 'group_size': '4'})
    """)
    infer = dedent("""
        from gptqmodel_torch.awq import awq_linear
        x = torch.randn(2, 3, 12)
        groups = layer.weight.detach().reshape(16, 3, 4)
        low = groups.amin(-1, keepdim=True).clamp(max=0)
        high = groups.amax(-1, keepdim=True).clamp(min=0)
        for bits in range(2, 9):
            with safe_open(f'{path}/{bits}.safetensors', framework='pt') as archive:
                packed = {key: archive.get_tensor(key) for key in archive.keys()}
                layout = {key: int(val) for key, val in archive.metadata().items()}
            limit = (1 << bits) - 1
            scale = (high - low).clamp(min=1e-5) / limit
            zero = (-low / scale).round().clamp(0, limit)
            codes = ((groups / scale).round() + zero).clamp(0, limit)
            reference = ((codes - zero) * scale).reshape_as(layer.weight)
            actual = awq_linear(x, **packed, **layout)
            torch.testing.assert_close(actual, torch.nn.functional.linear(x, reference, layer.bias))
    """)
    for stage in (quantize, infer):
        subprocess.run([sys.executable, "-c", imports + stage, str(tmp_path)], check=True)


def test_standalone_quantization_rejects_invalid_inputs():
    import pytest
    import torch

    from gptqmodel_torch.awq import awq_linear
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight = torch.randn(16, 12)
    with pytest.raises(ValueError, match="divisor"):
        quantize_awq_weight(weight, group_size=5)
    with pytest.raises(ValueError, match="divisible by 8"):
        quantize_awq_weight(weight[:7], group_size=4)
    packed = quantize_awq_weight(weight, group_size=4)
    with pytest.raises(ValueError, match="Scale group count"):
        awq_linear(weight[0], **packed, group_size=6, bits=4)
    with pytest.raises(ValueError, match="Packed AWQ shapes"):
        awq_linear(weight[0], **{**packed, "qzeros": packed["qzeros"][:, :1]}, group_size=4, bits=4)
    weight[1, 2] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        quantize_awq_weight(weight, group_size=4)
