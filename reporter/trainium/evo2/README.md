# Evo 2 on AWS Trainium2

A port of Arc Institute's StripedHyena to native PyTorch, so that Evo 2 runs
unchanged on `torch.device("neuron")` and on the host CPU: no vortex, no
TransformerEngine, no flash-attn, no CUDA. [VENDORED.md](arc/VENDORED.md) gives
the source, the license and every patch applied to the architecture.

Three models use it, all reading out at `blocks.10.mlp.l3`, so all three build
the first 11 blocks of a 25-block or 32-block stack:

| alias | Arc checkpoint | FP8 input projections |
| --- | --- | --- |
| `evo2_1b` | `arcinstitute/evo2_1b_base` | yes, emulated |
| `evo2_7b` | `arcinstitute/evo2_7b` | no |
| `evo2_7b_base` | `arcinstitute/evo2_7b_base` | yes, emulated |

Arc trained Evo 2-1B and Evo 2-7B Base with TransformerEngine's FP8 input
projections. Those are not an implementation detail: running Evo 2-1B without
them costs 43 points of next-nucleotide accuracy. `fp8.py` reproduces TE 2.3's
delayed scaling and its rounding exactly, which is what makes those two models
portable at all. [`docs/trainium.md`](../../../docs/trainium.md) has the
accuracy measured against an H200.

## What the port is verified against

`blocks.10.mlp.l3`, this port against vortex 0.0.2, both on the host CPU, from
the same weights and inputs:

```
rel_err = 2.145839e-06   max_abs = 5.215406e-07   cosine = 1.0000000
```

That is fp32 reduction-order noise, which is the claim the vendoring rests on:
the port is the same function as vortex, re-expressed in operations Neuron can
compile.

Device against host, for Evo 2-7B in fp32, over three optimizer steps with
LoRA rank 8:

```
w0  0 real disagreements of 74 (exactly 0.0)   g1  0 of 74    wN  0 of 74
hidden0 9.61e-05    stream relerr(delta_k) <= 1.63e-04, 1-cos <= 1.3e-08
losses agree to ~3e-05    structural mismatches 0    get_fallback_ops() empty
```

`reporter/trainium/qualify/gate.py` is the current, stricter form of that
comparison, and `gates.json` records what each model scored. In bfloat16 the
residual stream is bf16-exact at every module boundary, so bfloat16 is the arm
to compare when a reference was produced in bfloat16; it beats fp32 on every
group.

## Layout

| path | role |
| --- | --- |
| `arc/` | Arc's StripedHyena definition, vendored and patched for Neuron |
| `arc/hyena.py` | the Hyena cascade, including the NKI linear scan that replaces the FFT long convolution |
| `arc/loading.py` | Arc's checkpoint loader, including the mandatory `Wqkv` relayout |
| `backbone.py` | `Evo2TrnBackbone`, a subclass of the benchmark's own `Evo2Backbone`, so LoRA placement and the block-range regex stay the benchmark's code |
| `fp8.py` | TransformerEngine FP8 rounding, delayed scaling and the fitted Hopper accumulation |

The benchmark's own model and training code is not modified. Every rewrite is
applied as a context manager, on every device, so a host run and a device run
exercise one identical code path.

## Gotchas worth knowing

- **`torch_xla` is not the target.** This is the native PrivateUse1 backend:
  `--device neuron` works, `--device xla` does not.
- **Arc's `Wqkv` needs a relayout at load time**, head-major to three-major.
  Skipping it silently scrambles q, k and v across heads
  (`loading.convert_wqkv_column_split`).
- **Only the hcm and hcl filters are flipped** in the FFT to `conv1d` rewrite.
  vortex applies raw cross-correlation to the short and hcs filters, and that
  asymmetry is part of the trained definition.
- **A NEFF cache will serve kernels compiled under different `NEURON_CC_FLAGS`.**
  Clear it before concluding that a flag had no effect.
- **`load_into(dtype=...)` rounds the weight values and does not set the
  module's dtype.** `load_state_dict` copies into parameters that already exist
  in fp32, so that argument alone leaves bf16 values with fp32 compute.
  `Evo2TrnBackbone.__init__` casts after loading; any other caller must check
  `next(module.parameters()).dtype` rather than the argument it passed.
- **The 7B architecture depends on the evo2 release, not only on the file.**
  evo2 0.6.0 flipped `use_fp8_input_projections` from False to True for 7B, and
  its `evo2-7b-8k.yml` carries an `interleave: True` that vortex 0.0.2's copy of
  the same file omits. vortex reads its config through a `dotdict` whose
  `__getattr__` is `dict.get`, so an absent key silently reads as off. The
  configs here are pinned to evo2 0.1.0 for that reason.
- **Set the four `TORCH_NEURONX_*` cache directories** before importing
  `torch_neuronx` on a shared machine. They default under `/tmp` and belong to
  whoever ran Neuron first, and the resulting `PermissionError` surfaces as a
  misleading "Compilation error".
- **Merging LoRA and then calling `forward` double-counts the adapter.** That is
  a property of the benchmark's `lora_evo2`, not of the port: merging is only
  safe for exporting `base.weight`.
