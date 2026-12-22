# Models

Every model in the [README table](../README.md#models) is the implementation we used for the paper. Its config in `configs/backbones/` pins the checkpoint (`huggingface_id`, a 40-character `revision`, and any `code_revision`), the context length, LoRA targets, quantization, the paper's micro-batch (`training_overrides`) and the paper's `precision`. Its implementation file in `reporter/models/` loads that checkpoint and returns per-nucleotide embeddings. A shared convolutional head turns those embeddings into predictions.

## Weights

Weights download through the Hugging Face cache on first use (`HF_HOME` or `HF_HUB_CACHE`). Once everything is cached, `HF_HUB_OFFLINE=1` prevents network access. Some providers require an account, accepting access terms and a token (`hf auth login`). This applies to the NTv3 and JEPA-NTv3 checkpoints, and access to the MLM baseline checkpoints may need to be granted. Weight licenses come from each provider.

All models except the From-Scratch Baseline read genomic flanks around each assayed sequence. You can download the task's reference genomes with `reporter download genomes --genome <name>`, or omit `--genome` to fetch all 283 FASTAs (13 GiB, with about 25 GiB of working space).

## Extra runtimes

| Models | Requirement |
| --- | --- |
| Evo 2 | A separate environment ([below](#evo-2)) |
| Caduceus-PS, PlantCAD2, ArGamba, BiGamba | Mamba and causal-convolution CUDA kernels matching your PyTorch build |
| GPN-Brassicales | `pip install -e '.[gpn]'` |
| AlphaGenome | `pip install -e '.[alphagenome]'` and its checkpoint ([below](#alphagenome)) |
| Configs with `quantization: nf4` (Carbon, NTv3, JEPA-NTv3, MLM baselines, SpeciesLM) | A CUDA GPU. These load 4-bit weights with bitsandbytes for LoRA. |

## AlphaGenome

```bash
reporter download checkpoints --model alphagenome
pip install -e '.[alphagenome]'
```

This verifies the size and SHA-256 recorded in [checkpoints.json](../configs/checkpoints.json) and writes `data/assets/checkpoints/alphagenome/model_all_folds.safetensors`. The runtime is `alphagenome-pytorch==0.3.1`. The [model card](https://huggingface.co/gtca/alphagenome_pytorch) links the model terms. REPORTER uses AlphaGenome's convolutional encoder with a 2,048-bp input.

## Evo 2

Evo 2 needs its own Python 3.12 environment with the pins in [evo2-cuda12.8-linux-py312.txt](../requirements/evo2-cuda12.8-linux-py312.txt). Install PyTorch 2.7.0 from the CUDA 12.8 index, then Flash Attention 2.8.0.post2 and Transformer Engine 2.3.0 with `--no-build-isolation`, then Evo 2 0.6.0, Vortex (`vtx`) 1.1.0 and `pip install -e '.[train]'`. Building the extensions needs a matching CUDA toolkit.

Evo 2-1B and Evo 2-7B Base (`evo2_1b`, `evo2_7b_base`) keep the upstream FP8 input projections, which need a Hopper GPU (H100 or H200). Evo 2-7B (`evo2_7b`) sets `use_fp8_input_projections: false` and also runs on an A100. Setting the same option for `evo2_7b_base` lets it run on an A100 too, but it then differs from the paper's configuration. The run ID records the change.

## NTv3-650M-Post

NTv3-650M-Post takes a species token alongside the sequence. Human, mouse, *Drosophila*, *Arabidopsis* and maize use their own tokens. Other species use the nearest clade in the model's 24-species vocabulary (`nearest_clade_v1`, implemented in [ntv3_species.py](../reporter/models/ntv3_species.py)):

| Organism | Token | Basis |
| --- | --- | --- |
| Sorghum | `zea_mays` | Shared Andropogoneae clade |
| Tomato | `arabidopsis_thaliana` | Tie with soybean and cotton at Pentapetalae |
| Yeast | `human` | All 18 animal tokens tie at Opisthokonta |
| *E. coli* and mixed prokaryotes | Not eligible | No bacterial or archaeal token |

The rule uses NCBI Taxonomy lineages. Human and *Arabidopsis* are the declared tie-breaks. No assay labels select tokens, and unknown assemblies fail rather than fall back.

## Adding your own model

1. **Adapter.** If your checkpoint fits an existing family, reuse its class. Otherwise copy the template [example_dna.py](../reporter/models/example_dna.py), subclass `Backbone`, set a unique `FAMILY`, decorate it with `@register_backbone` and import it in [models/__init__.py](../reporter/models/__init__.py). Import optional runtimes inside the constructor so other models stay usable.
2. **Config.** Copy `configs/` to `my_configs/` and add `my_configs/backbones/my_model.yaml`, starting from a similar model. Set `name`, `family`, the checkpoint and its pinned revision, `context_size`, `precision`, `supported_protocols`, and LoRA targets and quantization if supported. Add `my_model` to the `compatible_backbones` of each eligible task in `my_configs/tasks/`. The value, `native`, `transfer` or `agnostic`, is descriptive only.
3. **Check and run.**

   ```bash
   python examples/custom_model.py --output /tmp/custom-model   # template on synthetic data, offline
   reporter run --configs my_configs --task human_tx_a25 --model my_model --dry-run
   reporter run --configs my_configs --task human_tx_a25 --model my_model --smoke
   reporter run --configs my_configs --task human_tx_a25 --model my_model
   ```

The template `examples/custom_model.py` calls `validate_model` from [validation.py](../reporter/experiments/validation.py), which checks gradients, mask alignment, finite outputs and checkpoint reload on a small sample. You can run it on your adapter before a full run.

<details>
<summary>Adapter interface</summary>

| Interface | Requirement |
| --- | --- |
| Constructor | Accept `alias`, `dtype`, `quantize` and `random_init`. Read settings with `resolve_backbone(alias)`. |
| `module` | PyTorch module with serializable parameters and buffers |
| `tokenizer` | Accepts sequences and `max_length`, returns padded integer tokens, exposes `pad_token_idx` |
| `embedding_dim` | Width of the encoder states |
| `hidden_states(module, input_ids, attention_mask)` | Returns `[batch, nucleotide_positions, embedding_dim]` aligned with the assay mask. Uses the passed module so adapters participate. |
| `tokens_to_nucleotides(token_length)` | Maps token length to nucleotide length. Override for non-base tokenizers. |
| `nucleotides_to_tokens(nucleotide_length)` | Token budget for a window of that many bases. Override when tokenization adds non-nucleotide tokens, or the collator truncates the window. |
| `pad_to_multiple_of`, `crop_offset` | Padding and output cropping |
| `flank_size(oligo_length)` | Left and right context in bases within the input cap |
| `apply_lora(config)` | Creates LoRA adapters. Override for runtimes that cannot use PEFT. |

K-mer, BPE, pooled, cropped and special-token outputs need explicit alignment. See Carbon for nucleotide expansion and the CNN adapters for cropped outputs.

</details>
