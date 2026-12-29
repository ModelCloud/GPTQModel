# Choosing module names for mixed precision

A published checkpoint can store `model.layers.0.self_attn.q_proj.weight`
while its loaded decoder exposes `model.layers.0.self_attn.q`. The loader
resolves the rename before planning storage. A tensor key includes the
parameter name. A module rule ends at the module that owns that parameter.

## Pick the control for the job

| Goal | Example for a decoder with split projections | How it matches |
| --- | --- | --- |
| Select dense weight storage on load | `DtypeConfig(dynamic={"model.layers.*.self_attn.q": torch.float32})` | Shell glob over module paths. The first match wins. Unused patterns raise an error. |
| Quantize the query projection of layer zero at 8 bits | `RecipeMix("gptq:int4").override(T.layers([0]).attn().proj("q"), "gptq:int8")` | Structured targets are checked against the loaded model before calibration. |
| Change an existing GPTQ rule | `GPTQConfig(dynamic={r"^model\.layers\.0\.self_attn\.q$": {"bits": 8}})` | PCRE expression over module paths. Exclusions run first. An unmatched expression can silently do nothing. |
| Inspect the storage of one parameter | `model.dtypes.for_tensor("model.layers.0.self_attn.q.weight")` | Exact tensor name. Check that it exists first because unknown names return the compute dtype. |

Use `model.model.named_modules()` on a loaded GPT-QModel wrapper to inspect
module paths. For a parameter, use `model.model.named_parameters(remove_duplicate=False)`
to include shared aliases. A direct rename preserves the individual stored
dtypes of a weight and its bias. A shared parameter cannot satisfy conflicting
storage requests. See [dense storage rules](loader-quantized-redirect.md#checkpoint-names).

## Check an exception offline

This example assigns 4 bits by default, keeps routed experts dense and
quantizes the experts in layer 2 at 8 bits. It resolves three sample paths
without loading a model.

```python
from gptqmodel import KEEP, RecipeMix

mix = RecipeMix("gptq:int4", experts=KEEP).layers([2], experts="gptq:int8")
config = mix.lower()

def bits_for(path):
    rule = config.resolve_module_config(path)
    return None if rule.excluded else rule.get("bits", config.bits)

assert bits_for("model.layers.1.self_attn.q") == 4
assert bits_for("model.layers.1.mlp.experts.0.up") is None
assert bits_for("model.layers.2.mlp.experts.0.up") == 8
```

A whole-layer recipe leaves a kept part alone. Naming the part explicitly
in `.layers(..., experts=...)` creates the exception above. A direct
`.override(...)` that tries to quantize a kept part raises an error.
These assertions check the policy only. Run against your model to confirm
that its module tree contains the requested targets.

## Check the deployment layout

A native block may expose `fused_qkv` or `fused_gate_up` instead of split
modules. A serving engine may also merge separately stored projections
at load time. Keep the precision and group settings compatible across
all the projections the engine merges. Check the saved checkpoint in
the intended runtime before starting a larger conversion.

[Recipe API](quantize-api.md) · [Fused modules](support-matrix.md#mixed-precision-and-fused-modules) · [Modeling vocabulary](../MODELING_VOCABULARY.md)
