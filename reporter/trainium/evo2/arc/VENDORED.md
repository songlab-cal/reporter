# Vendored: Evo 2 / StripedHyena (Arc Institute)

## Source

| | |
|---|---|
| model definition | [`Zymrael/vortex`](https://github.com/Zymrael/vortex) — `vortex/model/{model,engine,layers,attention,rotary,utils}.py` |
| architecture config | [`ArcInstitute/evo2`](https://github.com/ArcInstitute/evo2) — `evo2/configs/evo2-1b-8k.yml` |
| weights | [`arcinstitute/evo2_1b_base`](https://huggingface.co/arcinstitute/evo2_1b_base) — `evo2_1b_base.pt` |
| license | **Apache-2.0** (both repos) |
| read at | vortex `a37a9b4` (the last **0.0.2** commit — the version that produced the CUDA reference) cross-checked against HEAD `8b00afe`; evo2 `53f1959` |

Weights are Arc's own. The third-party HuggingFace re-upload
`Taykhoom/Evo2-1B-8K` is **not** used for either code or weights: its modeling
code does not reproduce Arc's numerics (measured), and its checkpoint stores a
pre-transformed `Wqkv` that silently conflicts with Arc's loader.

This is a **re-implementation against the source**, not a file copy: vortex's
modules are entangled with Triton kernels, TransformerEngine and multi-GPU
placement, none of which exist on this target. Every module here mirrors a named
vortex class and is verified against vortex's own execution (below).

## Verification

`blocks.10.mlp.l3` on the CUDA reference's own input, this port vs vortex 0.0.2
run on CPU:

```
rel_err = 2.145839e-06   max_abs = 5.215406e-07   cosine = 1.0000000
```

i.e. fp32 reduction-order noise.

## Patches

### 1. FFT long convolution → flipped depthwise causal `conv1d`  (`hyena.py`)

`neuronx-cc` cannot compile complex/FFT ops (`NCC_EVRF004`); in eager the torch
fallback errors outright (`aten::_fft_c2r ... complex dtypes are not supported
natively on Neuron`). Two sites replaced:

* `engine.fftconv_func` — the hcm inner filter (length 128)
* `engine.parallel_iir` — the hcl modal-FFT filter (length L)

A linear convolution with a real finite filter is exactly a depthwise causal
`F.conv1d` with the filter flipped and left padding `K-1`. The FFT normalisation
(`rfft(k)/n` combined with `irfft(..., norm="forward")`) cancels to a **plain
unscaled** convolution, so no `1/n` factor is introduced. Computed in fp32 to
match vortex's own fp32 FFT accumulation.

**Do not flip the short filters.** vortex applies raw `F.conv1d` —
cross-correlation, unflipped — to the outer length-3 featurizer and the hcs
length-7 inner filter. That asymmetry is part of the trained definition. Only the
two FFT sites above are true convolutions.

### 2. TransformerEngine `TELinear` → `nn.Linear`  (`layers.py`, `hyena.py`)

`use_fp8_input_projections` requires TE and a Hopper GPU. The parameter **name
and shape are preserved** (`projections.weight`, `[3*hidden, hidden]`) so Arc's
checkpoint loads without a key map. TE's FP8 `_extra_state` blobs are dropped —
they carry only amax/scale history, and the stored weights are unquantised
(verified: `blocks.0.projections.weight` absmax `0.2890625` equals the recorded
amax `0.2891`).

### 3. flash-attn → eager causal attention  (`attention.py`)

vortex selects `FlashSelfAttention` or its own `SelfAttention`; the latter is
plain causal `scaled_dot_product_attention` and is what runs when flash-attn is
absent — including in the H200 env that minted the CUDA reference. An explicit
`softmax(QK^T/√d + mask)V` variant is also provided (`use_sdpa=False`) because
the fused SDPA *backward* is a known Neuron failure at longer sequence lengths.

### 4. flash-attn RMSNorm and Triton RoPE → plain torch  (`layers.py`, `rotary.py`)

Both are vortex's own fallbacks, not new math. `RMSNorm` keeps vortex's exact eps
placement (added to the norm, outside the reciprocal). RoPE recomputes `inv_freq`
in fp32, matching vortex — which ignores the checkpoint's bf16 `inv_freq` buffer
whenever it is not already fp32.

### 5. KV cache / decode → removed

`use_cache=False`, static prefill only. Generation is out of scope for the LoRA
fine-tune, which reads out mid-stack and never decodes.

### 6. Multi-GPU placement, FlashFFTConv, activation logging → removed

`block_idx_to_device`, `cross_device_transfer`, `flashfftconv`, and vortex's
`print_activations` instrumentation. None are reachable on this target.

## Load-time transform that is NOT optional

`loading.convert_wqkv_column_split` ports vortex's savanna→vortex QKV relayout
(`vortex/model/model.py:880-904`, gated on `column_split: True`, which every Evo2
config sets — this is the only place that key is read).

Arc stores `Wqkv` head-major `(heads, 3, head_dim)`; `MHA.forward` unpacks
three-major. Skipping the transform changes `blocks.10.mlp.l3` by rel_err ~1.37
and silently scrambles q/k/v across heads in all four attention blocks.

## Deliberate structural difference

`StripedHyena(config, max_blocks=N)` builds only the first `N` blocks. The MPRA
fine-tune reads out at `blocks.10.mlp.l3`, so 11 of 25 suffice. vortex loads all
25 and then replaces the tail with raising sentinels to reclaim VRAM
(`Evo2Backbone._prune_blocks_past_mid`); building fewer is the same optimisation
applied earlier, and it means the read-out needs no exception raised from a
forward hook to short-circuit the stack — which would be hostile to graph capture
on device.

## A mismatch that FP8 explained

For a long time neither this port, nor vortex 0.0.2 executed on CPU, reproduced
the CUDA result for Evo 2-1B (rel_err 1.105), and vortex on CPU also failed Arc's
own accuracy oracle, scoring 33 percent where it asserts 79.556 percent. Since
the port matches vortex to 2e-6, the transcription was never the cause.

The cause was patch 2 above. Arc trained Evo 2-1B with TransformerEngine's FP8
input projections, and dropping them is not a small numerical difference: it
costs 43 points of next-nucleotide accuracy. Any execution without FP8, CPU
vortex included, lands near 34 percent. `reporter/trainium/evo2/fp8.py` emulates
TE 2.3's delayed scaling and rounding, after which Evo 2-1B scores 77.00 percent
on E. coli against an H200's 76.83 percent, agreeing with the H200's top
prediction at 99.0 percent of positions. The same applies to Evo 2-7B Base.
Evo 2-7B, which Arc trained with the projections off, never needed it.
