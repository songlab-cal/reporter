# Running on AWS Trainium2

`reporter run --device neuron` runs a model on a Trainium2 instance through native TorchNeuron (`torch.device("neuron")`). The adapters live in `reporter/trainium/`. They replace only the operations that the CUDA implementations take from CUDA-only libraries (`mamba_ssm`, `causal_conv1d`, flash attention, Transformer Engine, bitsandbytes), plus a few operations the Neuron compiler cannot lower. The training loop, loss, data, schedule and checkpoint selection are unchanged.

```bash
reporter run --task human_tx_s26_snp --model evo2_7b --device neuron --smoke
```

## Supported models

Every model in `configs/backbones/` has an adapter and has passed the device gate described below, except `glm2_150m` and `glm2_650m`. gLM2 tokenizes an element marker alongside the nucleotides, so an adapter has to carry its own token budget through the collator; it is not ported yet, and `reporter run --device neuron` refuses it with that reason.

| Model | Precision | Gate task | Protocol | Blocks replayed | Worst block error | Worst end-to-end gradient error | Worst host floor | What the adapter changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `evo2_7b` | bfloat16 | `mouse_tx` | 3 | 12 | 1.2% | 11% | 17% | Arc's StripedHyena in plain PyTorch, an NKI linear scan for the long Hyena filters, activation checkpointing |
| `evo2_1b` | bfloat16 | `mouse_tx` | 3 | 14 | 6.3% | 24% | 627% | The Evo 2 adapter with Transformer Engine's FP8 input projections emulated (see below) |
| `evo2_7b_base` | bfloat16 | `mouse_tx` | 3 | 12 | 12% | 6.6% | 414% | Same adapter as Evo 2-1B |
| `plantcad2_small` | bfloat16 | `at_promoter_j21` | 3 | 25 | 0.28% | 3.5% | 28% | Mamba2 state-space scan in PyTorch with float32 state accumulation, activation checkpointing |
| `plantcad2_medium` | bfloat16 | `at_promoter_j21` | 2 | 49 | 0.29% | 9.6% | 29% | Same adapter as Small |
| `plantcad2_large` | bfloat16 | `at_promoter_j21` | 2 | 49 | 0.37% | 4.5% | 7.9% | Same adapter as Small |
| `caduceus_ps` | float32 | `mouse_tx` | 2 | 5 | 9.2e-06 | 1.8e-05 | 1.6e-05 | The PlantCAD2 bridge with the Mamba-1 mixer and the NKI selective scan below |
| `argamba_dual` | float32 | `mouse_tx` | 2 | 9 | 6.0e-06 | 1.4e-05 | 1.0e-05 | Differentiable NKI linear recurrence, dense static experts, eager attention, NKI sequence reversal |
| `bigamba_dual` | float32 | `mouse_tx` | 2 | 9 | 6.6e-06 | 1.2e-05 | 1.6e-05 | Differentiable NKI linear recurrence for the Mamba-1 selective scan, NKI sequence reversal |
| `jepa_dnabert2` | float32 | `mouse_tx` | 3 | 13 | 3.4e-06 | 7.3e-05 | 1.2e-04 | Per-head matmul attention, dropout masks generated on the host |
| `dnabert2` | float32 | `mouse_tx` | 2 | 13 | 8.3e-06 | 2.4e-04 | 3.2e-04 | The encoder vendored for JEPA-DNABERT2 with the base weights; same adapter |
| `ntv3_8m` | bfloat16 | `mouse_tx` | 3 | 3 | 3.6% | 10% | 6.8% | NF4 weights expanded on the host (see below), average pooling as a mean, host dropout masks |
| `ntv3_100m` | bfloat16 | `mouse_tx` | 3 | 7 | 2.4% | 2.7% | 3.8% | Same adapter as NTv3-8M |
| `ntv3_650m` | bfloat16 | `mouse_tx` | 3 | 13 | 2.2% | 2.8% | 5.3% | Same adapter as NTv3-8M |
| `ntv3_650m_post` | bfloat16 | `mouse_tx` | 3 | 13 | 1.5% | 2.6% | 8.8% | Same adapter as NTv3-8M |
| `jepa_ntv3_100m` | bfloat16 | `mouse_tx` | 3 | 7 | 1.7% | 2.7% | 90% | Same adapter as NTv3-8M |
| `mlm_baseline_mm39` | float32 | `mouse_tx` | 3 | 73 | 0.15% | 0.4% | 1.5% | NF4 weights expanded on the host, host dropout masks |
| `mlm_baseline_hg38` | float32 | `human_tx_a25` | 2 | 73 | 6.0e-04 | 0.27% | 0.7% | NF4 weights expanded on the host, host dropout masks |
| `mlm_baseline_tair10` | float32 | `at_promoter_j21` | 2 | 73 | 8.4e-04 | 0.45% | 0.96% | NF4 weights expanded on the host, host dropout masks |
| `mlm_baseline_dm6` | float32 | `drosophila_enhancer` | 2 | 73 | 7.3e-04 | 0.3% | 0.57% | NF4 weights expanded on the host, host dropout masks |
| `mlm_baseline_scer` | float32 | `yeast_promoter` | 2 | 73 | 0.59% | 0.59% | 0.59% | NF4 weights expanded on the host, host dropout masks |
| `mlm_baseline_mg1655` | float32 | `ecoli_promoter_tss` | 2 | 73 | 8.3e-07 | 1.7e-05 | 0.69% | NF4 weights expanded on the host, host dropout masks |
| `specieslm_5prime` | float32, bfloat16 arithmetic | `yeast_promoter` | 3 | 13 | 0.2% | 2% | 5% | NF4 weights expanded on the host, host dropout masks; bfloat16 tolerances, since its NF4 layers compute in bfloat16 |
| `carbon_3b` | bfloat16 | `mouse_tx` | 2 | 1 (30 skipped) | 5.0e-07 | 44% | 140% | NF4 weights expanded on the host |
| `carbon_8b` | bfloat16 | `mouse_tx` | 2 | 1 (32 skipped) | 6.5e-07 | 100% | 94% | NF4 codes kept and expanded per layer call, because the expanded weights do not fit one core |
| `phylogpn` | float32 | `mouse_tx` | 2 | 41 | 2.2e-06 | 7.2e-06 | 1.8e-05 | Execution adapter only |
| `from_scratch_baseline` | float32 | `mouse_tx` | 2 | 49 | 8.1e-05 | 1.1% | 1.2% | Execution adapter only |
| `gpn_brassicales` | bfloat16 | `at_promoter_j21` | 2 | 26 | 1.3% | 7.5% | 14% | Execution adapter only |
| `marindna_m5_1` | float32 | `mouse_tx` | 2 | 1 (19 skipped) | 2.1e-06 | 3.2e-05 | 1.7e-05 | Execution adapter only |
| `alphagenome` | float32 | `mouse_tx` | 2 | 7 | 3.1e-06 | 2.2e-05 | 2.5e-04 | Max pooling as a fold over the window, weight variance written out |

Every adapter also computes the CNN head's full-width convolution as a matrix product, because the convolution's backward pass does not compile on Neuron.

`reporter/trainium/gates.json` holds each pass: the task, the gate protocol, the code and data identifiers, every summary quantity and the host fallbacks. All passes ran on a trn2.48xlarge, on one logical Neuron core, on 2026-12-22 and 2026-12-23. The thirteen protocol 3 records are from code id `6e57e9f6ea45`. Every pass was run from this package in the project's development repository, before it was added here, and a code id hashes every Python file under `reporter/trainium/`, so these ids name that tree's files rather than this one's. Adding the package here renamed the Evo 2 aliases to this repository's ids, keyed the FP8 check to the model that was built instead of to an alias, removed a copy of the Evo 2 branch from the Caduceus adapter, and reformatted the execution adapters. No kernel, tolerance or gate step was changed. The seventeen protocol 2 records are from earlier states of the package: nine from `87d196b317e7`, AlphaGenome's from `c2f6b71de5ed`, Caduceus-PS's and five MLM baselines' from `d5402176d705`, Carbon-3B's from `7020954c0185` and Carbon-8B's from `ea6efc08cc89`. Since those passes, the package changed four pieces of code that some of those models run: the Evo 2 loader, the sequence reversal (which now accepts every argument form torch does), host dropout (which now also covers `F.dropout` and attention), and the NF4 layers' construction check. To cover each change, one model that runs it was gated again at the committed code: Evo 2-7B non-base for the loader, PlantCAD2 Small for the reversal, JEPA-DNABERT2 for host dropout, and the mm39 MLM baseline and SpeciesLM for the NF4 layers and host dropout. All five passed, and every device result, from the block errors to the losses, came out identical to the earlier pass. The one difference is PlantCAD2 Small's worst host floor, which rose from 17 to 28 percent because this gate took four floor draws instead of two.

The block error is the largest relative L2 distance between the device and the host, over every replayed block and the head, for a block's outputs, parameter gradients and input gradients, all from identical inputs. The bound is 5 percent for bfloat16 and 1 percent for float32. A block whose host result itself moves by more than half that bound under rounding-sized weight changes is held to twice its own host floor instead (protocol 3; see below). That applies only to the first block of Evo 2-1B and Evo 2-7B Base, and the FP8 section explains why.

The end-to-end gradient error is the largest relative L2 distance between a device gradient and the host gradient, over the trainable tensors of the whole model. In bfloat16, rounding accumulates over the depth of a model, so this error is large on any pair of backends. Every value in the table is below the fixed bound or below twice what the host's own gradients move under rounding-sized weight changes (the host floor). The from-scratch baseline's 1.1 percent comes from one ReLU unit at zero.

Some backbone blocks cannot be replayed alone:

- MarinDNA's 19 blocks, Carbon-3B's 30 and Carbon-8B's 32 read state from the full forward pass, so only their heads were replayed. MarinDNA's end-to-end gradients match the host to 3e-5. Carbon is bfloat16, and its end-to-end gradients are the weakest evidence in the table. Carbon-8B's worst gradient is 100 percent from the host's, against a host floor of 94 percent, and 67 of its 136 trainable tensors passed only through the floor. Carbon-3B's worst is 44 percent, against a floor of 140 percent, with 58 of 128 tensors passing only through the floor. A wrong kernel inside a Carbon block could pass this gate.
- NTv3's convolution towers call the parts of each block rather than the block, so its replayed stack is the transformer, which holds the LoRA adapters.

AlphaGenome's `max_pool1d` and weight `var` have no Neuron lowering and fell back to the host CPU with the activations, so `reporter/trainium/alphagenome.py` rewrites both from operations that stay on the device.

A gate pass does not compare a full run with CUDA. `evo2_7b`, `plantcad2_medium`, `argamba_dual` and `bigamba_dual` trained and scored paper runs on Trainium2 from the sealed runtimes these adapters came from. From this package, only a `--smoke` run of `phylogpn` has been completed end to end.

`reporter.trainium.SUPPORT` holds this table, and [PROVENANCE.md](../reporter/trainium/PROVENANCE.md) lists the sealed runtime each imported file came from.

## NF4 models

Fourteen models fine-tune LoRA adapters on frozen 4-bit (NF4) weights: the four NTv3 models, JEPA-NTv3, the six species-specific MLM baselines, SpeciesLM, Carbon-3B and Carbon-8B. bitsandbytes stores each frozen weight as packed 4-bit codes and expands them inside a CUDA kernel on every call, and Neuron has no such kernel. The codes are a fixed function of the pretrained weights, so `reporter/trainium/nf4.py` quantizes on the host with bitsandbytes itself, expands each weight once with the library's own `dequantize_4bit`, and holds the expanded values in an ordinary linear layer. The arithmetic matches bitsandbytes: the input is cast to the compute dtype, multiplied once, and cast back.

Carbon-8B's expanded bfloat16 weights take 16 GB and do not fit beside training on one 24 GB core. For it, the adapter keeps one byte of code per weight plus the per-block scales, and expands each layer's weights while that layer runs, in the forward pass and again in the backward pass (`nf4_storage: codes`). Construction checks that this expansion equals the library's.

Quantizing on a CPU gives the same codes as on CUDA, except for about one weight in a million, which lands one code step away. On five matrices measured on an A100, that step was 0.4 percent of its block's scale.

Library attention code applies dropout through `F.dropout` and `scaled_dot_product_attention` rather than through a module. The device does not restore its own random streams exactly, so a resumed run would draw different masks. On the device, those masks are drawn on the host, from the generator that checkpoints restore. NTv3's non-overlapping average pooling has no Neuron lowering and is computed as a reshape and a mean.

## Evo 2-1B and Evo 2-7B Base: FP8 input projections

Both models were trained with their Hyena input projections in FP8 through Transformer Engine, and both depend on it. Without the FP8 rounding, Evo 2-1B predicts 34 percent of the next nucleotides on E. coli, where the H200 predicts 77 percent. `reporter/trainium/evo2/fp8.py` applies the FP8 rounding in float32 and multiplies the rounded values:

- The input and the weight are rounded to E4M3, and the incoming gradient to E5M2.
- The scaling is Transformer Engine's delayed scaling. Its parts are a 16-step amax history and scales read from the checkpoint's `_extra_state`. Every layer's statistics are folded together at the end of each pass, and a checkpointed block's second run uses the scales of its first.
- Against Transformer Engine 2.3 on an H200, the rounded operands and every scale and history update are bit-identical, and the gradients agree to bfloat16 rounding.
- Rounding uses only comparisons and multiplications by exact powers of two, so the device and the host compute the same values. The device checks at start-up that its rounding equals the host's on every FP8 value, on every tie and at the saturation limits.

The engine's forward product uses Hopper's fast FP8 accumulation, which keeps about 14 bits while it sums. In Evo 2-1B's first block the mixer's output nearly cancels the embedding it is added to (each has norm 24.8, and their sum 2.5). That layer's accumulation error, 1.6 percent of the exact product, is therefore part of the trained model. With the exact product, the read-out lands 110 percent away from the GPU's. The first layer's input depends only on the token at each position, so the adapter computes that layer's output once per token on the host, with a model of the accumulation fitted to the GPU's outputs, and gathers it on the device. The other layers use the exact product, which is 0.3 to 0.7 percent from the GPU's.

The two models were compared with vortex and Transformer Engine on an H200, on three 2,048-base E. coli windows (5,373 scored positions):

| Model | Next-nucleotide accuracy, H200 | Port, host | Same argmax as the H200 | Read-out on random sequences, relative L2 (cosine) |
| --- | --- | --- | --- | --- |
| `evo2_1b` | 76.83% | 77.00% | 99.0% | 9.9% (0.995) |
| `evo2_7b_base` | 82.86% | 82.69% | 99.0% | 12.7% (0.992) |

The fitted accumulation leaves 0.36 percent between the port's first layer and the GPU's: 63 percent of its outputs are equal, and the rest are one bfloat16 step away. That residual, amplified by the cancellation, is most of the read-out difference. None of the summation orders tried removed it. The same cancellation makes the first block the one place where rounding-sized weight changes move the host's own block results by more than the bound. The device's first-block LoRA gradients differ from the host's by up to 6.3 percent in Evo 2-1B (host floor 17 percent) and 12 percent in Evo 2-7B Base (host floor 27 percent), inside twice those floors. Every other Evo 2 block is within 4.1 percent of the host in Evo 2-1B and 2.7 percent in Evo 2-7B Base.

## Caduceus-PS

The PlantCAD2 bridge admitted only Mamba2. Caduceus-PS is a Mamba-1 model, so it runs on the reference Mamba-1 mixer of `gamba/reference/mamba.py`, with the BiGamba NKI selective scan and Caduceus's reverse-complement weight tying, in float32.

## The device gate

`reporter/trainium/qualify/gate.py` checks one model on one Neuron core against the host CPU. It needs the task's processed data and reads only training and validation rows.

```bash
NEURON_RT_VISIBLE_CORES=0 python -m reporter.trainium.qualify.gate \
    --task mouse_tx --model phylogpn --data-root data --output gate/phylogpn
```

The gate builds the model on the host with the adapter's host kernels, then on the device with the full adapter, from the same weights and rows. The device passes when all of the following hold.

1. **Block replay.** Each block of the backbone's main stack, and the head, is run alone on the device from the host's own input and incoming gradient for that block. Its outputs, parameter gradients and input gradients match the host. The main stack is the one with the most trainable weights, then the most weights, among the backbone's stacks whose every block the forward pass calls.
2. **End to end.** Validation outputs, the training loss and the gradient of every trainable tensor match the host.
3. The trainable weights after three AdamW updates match the host. So do the FP8 layers' scales and amax histories: the forward records within the output bound, and the backward records, which are maxima of gradients, within twice the worst end-to-end gradient error.
4. The loss on a few rows falls below its starting value within eight training-mode updates.
5. A checkpoint taken on the device resumes to the same next update.
6. Every operation that fell back to the host CPU is in `ALLOWED_FALLBACKS`: device transfers, the argmax that locates the assayed span, the `xlogy` of the count loss, and the scalar powers inside AdamW. None of them carries model activations.

| Precision | Block replay, relative L2 | Outputs (relative, absolute) | Loss | End-to-end gradient, relative L2 | Three updates, relative L2 |
| --- | --- | --- | --- | --- | --- |
| float32 | 0.01 | 1e-3, 1e-4 | 1e-3, 1e-4 | 0.01 | 0.05 |
| bfloat16 | 0.05 | 5e-2, 1e-2 | 2e-2, 1e-3 | 0.05 | 0.5 |

A compared tensor also passes when its largest absolute difference is below 1e-5. A float32 model whose frozen layers compute in bfloat16 (SpeciesLM's NF4 layers) is held to the bfloat16 bounds.

**Why the block replay.** End-to-end bfloat16 gradients differ between any two backends, because rounding accumulates over the depth of the model and flips ReLU gates. In November 2026 the full-model 5 percent bound rejected Evo 2-7B on Trainium2, and it also rejected an A100 against an H200. The acceptance policy adopted then (`evo2_nonbase_bf16_hardware_aware_v3`) checks each block from identical inputs, where nothing accumulates and a wrong kernel shows. The gate applies that check to every model, with the host standing in for the CUDA reference. A block that reads state left behind by the full forward pass cannot run alone, and neither can a block the forward pass never calls; the gate skips such blocks and lists them in `result.json`.

**Noise floors.** The gate scales every weight by `1 + e * normal`, where `e` is 1e-6 for float32 and 2^-9 for bfloat16. It then recomputes on the host, over `--floor-draws` draws (4 by default; the recorded gates used 2 to 8), both the end-to-end gradients and every replayed block's results. A tensor's floor is its largest relative L2 change over the draws. A device result passes when its error is below the fixed bound or below twice its floor. This stands in for the November policy's hardware control, which needed two CUDA machines. `result.json` records each tensor's floor and bound, and lists the tensors that passed only through the floor.

**Protocols.** Protocol 3 added the block floors, the FP8 statistics, and the rule that the main stack must be one whose blocks the forward pass calls. Under protocol 2, the main stack was the largest by weight anywhere in the model. In every protocol 2 record in the table, that stack is a backbone stack whose blocks were all called, or were skipped for reading graph state, so its replay was valid. Protocol 3's ranking by trainable weights might have picked a different backbone stack in some of these models. Protocol 2 held every block to the fixed bound, which is never looser than protocol 3's, and none of these models has FP8 layers.

The gate does not compare a full run with CUDA. Before reporting a Trainium result for a model, also complete `reporter run --device neuron` for one task and compare its test metrics with a CUDA run of the same model and task.

**One process per Neuron core.** Starting a second process on a core that another process holds can lock up the kernel of the whole instance. This was observed on 2026-12-22 with the Neuron driver on kernel 6.17. Take a lock per core before launching, for example `flock -n /run/lock/neuron-core-0.lock python -m ...`.

## Requirements

Native TorchNeuron and `nkilib` come with the AWS Neuron deep learning AMI and are not installable from PyPI on other machines. The adapters also need `einops`, and the NF4 models need `bitsandbytes`, whose CPU path quantizes the weights. The gate's host reference (`--host-only`) and `python -m pytest -q tests/test_trainium.py`, which checks each rewritten operation against a plain reference on the CPU, run on any machine.
