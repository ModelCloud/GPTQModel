# Package layering

The repository has four importable packages. They form a one-directional
graph; an arrow points from a package to something it may import.

```
gptqmodel_torch        (leaf: standalone gptqmodel-torch wheel)
   ↑            ↑
gptqmodel_nfx   gptqmodel_ext
   ↑            ↑
        gptqmodel        (main distribution)
```

## Rules

- **`gptqmodel_torch` is the leaf.** It must never import `gptqmodel` or
  `gptqmodel_nfx`, because it also ships as the standalone `gptqmodel-torch`
  source wheel.
- **`gptqmodel_nfx`** may import `gptqmodel_torch`, but not `gptqmodel`.
- **`gptqmodel_ext`** holds compiled-kernel sources and may import the lower
  layers, not `gptqmodel`.
- **`gptqmodel`** may import all three.

`tests/test_package_layering.py` enforces the rules.

## Sharing code between layers

Anything two lower layers need lives in `gptqmodel_torch`, never in a private
copy. The torch <-> MLX conversion is the reference example:
`gptqmodel_torch/mlx_bridge.py` owns it, and
`gptqmodel_nfx/_mlx_bridge.py` plus `gptqmodel_torch/linalg/_bridge.py` both
import from it.

`gptqmodel_nfx._mlx_bridge.to_torch` always returns an owned copy. The linalg
kernels call `gptqmodel_torch.mlx_bridge.move_to_torch`, which keeps a
zero-copy DLPack view for a Metal destination so the kernels stay inside their
speed envelope.

## Adding a shared helper

1. If only `gptqmodel` uses it, put it in `gptqmodel`.
2. If a lower layer also needs it, put it in `gptqmodel_torch` and import it
   from there.
3. Never reach upward, and never copy the implementation down.
