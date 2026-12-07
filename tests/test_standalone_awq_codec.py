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
