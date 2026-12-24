# Provenance of the Trainium adapters

Each file below was copied from a sealed runtime that ran on Trainium2 in October and November 2026, during the
work the paper reports. Those runtimes are internal records and are not part of this repository; they are named here,
with the SHA-256 of each file taken from them, so that the copy can be checked against its source. Only import paths
were rewritten, except where noted at the end.
`evo2/backbone.py`, `evo2/arc/` and `head.py` come from `evo2_7b_nonbase_aws_20261105/runtime_candidate_v6/native_evo/trn_models/`,
itself derived from branch `Evo2-trn-port` at commit 8471c54.

| Source SHA-256 | Source | Destination |
| --- | --- | --- |
| `9637f84ffd796f42` | `evo2_7b_nonbase_aws_20261105/runtime_candidate_v6/upstream/evo2-7b-1m.yml` | `reporter/trainium/evo2/arc/evo2-7b-1m.yml` |
| `8c2ffc8a7b8c066f` | `aws_reevaluation_20261031/runtime_argamba_production_v3/gamba_adapters.py` | `reporter/trainium/gamba/adapters.py` |
| `e6a85820d4337d99` | `aws_reevaluation_20261031/runtime_argamba_production_v3/mamba_scan.py` | `reporter/trainium/gamba/mamba_scan.py` |
| `6fa74fb0cf80880c` | `aws_reevaluation_20261031/runtime_argamba_production_v3/reverse_nki.py` | `reporter/trainium/gamba/reverse_nki.py` |
| `2093059bfccef15f` | `aws_reevaluation_20261031/runtime_argamba_production_v3/static_experts.py` | `reporter/trainium/gamba/static_experts.py` |
| `ffd35e16196a1f29` | `aws_reevaluation_20261031/runtime_argamba_production_v3/gamba_checkpointing.py` | `reporter/trainium/gamba/checkpointing.py` |
| `00420e502a4be2bb` | `aws_reevaluation_20261031/runtime_argamba_production_v3/gamba_reference/mamba.py` | `reporter/trainium/gamba/reference/mamba.py` |
| `3fed8e037de34139` | `aws_reevaluation_20261031/runtime_jepa_production_v2/safe_jepa_attention.py` | `reporter/trainium/jepa_dnabert2/safe_jepa_attention.py` |
| `8a5f54ad4171be60` | `aws_reevaluation_20261031/runtime_jepa_production_v2/independent_matmul.py` | `reporter/trainium/jepa_dnabert2/independent_matmul.py` |
| `84f3d66baf51243c` | `aws_plantcad_evo2_20261014/launch_20261018/runtime_plant_util_f_v2_20261019/native_plant/ops.py` | `reporter/trainium/caduceus/ops.py` |
| `b32eea7219e154ed` | `aws_plantcad_evo2_20261014/launch_20261018/runtime_plant_util_f_v2_20261019/native_plant/bridge.py` | `reporter/trainium/caduceus/bridge.py` |
| `2c34e6f40babc3b1` | `aws_plantcad_evo2_20261014/launch_20261018/runtime_plant_util_f_v2_20261019/native_plant/reversal.py` | `reporter/trainium/common/reversal.py` |
| `ef17a84462688cd2` | `aws_reevaluation_20261031/runtime_argamba_production_v3/native_adam.py` | `reporter/trainium/common/adam.py` |
| `06500a323e5508a3` | `aws_reevaluation_20261031/runtime_argamba_production_v3/native_scheduler.py` | `reporter/trainium/common/scheduler.py` |
| `35fdca6f31e597cf` | `aws_reevaluation_20261031/runtime_argamba_production_v3/host_dropout.py` | `reporter/trainium/common/host_dropout.py` |
| `c3f37be833382b28` | `evo2_7b_nonbase_aws_20261105/runtime_candidate_v6/native_execution.py` | `reporter/trainium/execution/evo2.py` |
| `621c49dc186d6984` | `aws_reevaluation_20261031/runtime_argamba_production_v3/native_execution.py` | `reporter/trainium/execution/gamba.py` |
| `f91a1c771844b6c8` | `aws_reevaluation_20261031/runtime_jepa_production_v2/native_execution.py` | `reporter/trainium/execution/jepa_dnabert2.py` |
| `1bfad26d3c5457a1` | `aws_plantcad_evo2_20261014/launch_20261018/runtime_plant_util_f_v2_20261019/native_execution.py` | `reporter/trainium/execution/caduceus.py` |
| `f6bb4cd9cf3497ff` | `aws_reevaluation_20261031/phylogpn_execution.py` | `reporter/trainium/execution/phylogpn.py` |

## Edits beyond import paths

- `gamba/adapters.py`: removed the two `@register_backbone` decorators, so importing the module no longer replaces the CUDA backbone classes. `reporter.trainium.session` registers them for the duration of a run.
- `jepa_dnabert2/safe_jepa_attention.py`: added `uninstall()`.
- `execution/evo2.py`, `execution/caduceus.py`: `adapter_identity()` now hashes every Python file in `reporter/trainium/`.
- `evo2/backbone.py`: reads `arc/evo2-7b-1m.yml` from the package instead of the runtime's `upstream/` directory.
- The sealed runtimes' own gate scripts (`qualify_*.py`), throughput experiments (`parallel_*`, `compiled_blocks*`, `serial_reference`), NF4 emulation (`portable_nf4.py`) and `native_rng.py` were not kept: nothing in this package used them and they could not run outside the sealed runtime layout. `qualify/gate.py` is new and replaces the gate scripts.
- `caduceus/reversal.py` moved to `common/reversal.py`, because the Gamba session now uses it too. The sealed Gamba runtime left sequence flips to the compiler, which takes over ten minutes per tensor shape.
- `caduceus/bridge.py`, `evo2/backbone.py`: dropped `local_files_only=True`, so pinned weights download on first use as they do on CUDA.
- `execution/gamba.py`, `execution/jepa_dnabert2.py`: import `common.host_dropout` under its package name.
- `caduceus/bridge.py`: activation checkpointing now also applies in evaluation mode on the device whenever gradients are enabled. The sealed runtime checkpointed only in training mode, and the gate's evaluation-mode backward pass ran out of device memory.
- `caduceus/bridge.py`: adds `current_caduceus_ps()` and `native_mamba()`, which give Caduceus-PS the Mamba-1 mixer of `gamba/reference/mamba.py` with its selective scan from `gamba/mamba_scan.py`. The sealed runtime admitted only the pinned PlantCAD2 (Mamba2) models.
- `common/reversal.py`: the `flip` patch accepts every argument form torch accepts; Caduceus calls `flip(dims=...)`.
- `common/host_dropout.py`: adds `functional()`, which draws the masks of `F.dropout` and of `scaled_dot_product_attention` on the host for tensors on the device; library attention code uses those rather than a dropout module.
- `evo2/arc/hyena.py`, `evo2/arc/loading.py`, `evo2/arc/model.py`, `evo2/backbone.py`, `execution/evo2.py`: the FP8 input projections of Evo 2-1B and Evo 2-7B Base (`evo2/fp8.py`), the Transformer Engine records in their checkpoints, and the 1B model's hidden size in place of a hard-coded 4096.
- `execution/evo2.py`, `execution/caduceus.py`: each now admits only its own family, instead of carrying a copy of
  the other's branch, and both were reformatted to this repository's style. The Evo 2 adapter decides whether to
  verify FP8 rounding from the model it built (`Evo2TrnBackbone.uses_fp8`, keyed off the checkpoint's pinned
  revision) rather than from the model's alias, because this repository's `evo2_7b` is the 7B trained without FP8
  and its `evo2_7b_base` is the one trained with it.
- The aliases in `__init__.py`, `gates.json` and `docs/trainium.md` are this repository's model ids. The sealed
  runtimes and the gate records were made under the development repository's ids, where `evo2_7b_nonbase` is this
  repository's `evo2_7b`, and `evo2_7b` is this repository's `evo2_7b_base`. The configs themselves are identical
  under both names, field for field, and no checkpoint or revision changed.
- New files, not from a sealed runtime: `qualify/gate.py`, `execution/plain.py`, `jepa_dnabert2/dnabert2.py`, `alphagenome.py`, `nf4.py`, `evo2/fp8.py`, `common/pooling.py`, `gates.json`. `nf4.py` replaces the sealed runtimes' `portable_nf4.py`, which emulated the 4-bit format by hand; it calls bitsandbytes on the host instead.
