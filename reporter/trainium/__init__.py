"""
Run REPORTER models on AWS Trainium2 through native TorchNeuron (`torch.device("neuron")`)

`reporter run --device neuron` enters `session(alias)`, which swaps in the model's
Trainium adapter and the matching execution adapter for the duration of the run. The
training loop, loss, data, schedule and checkpoint selection are the benchmark's own.

Most adapters were imported from sealed runtimes that ran on Trainium2 in October and
November 2026 (`PROVENANCE.md` lists each source file and its SHA-256). A model counts
as gated once `qualify/gate.py` has passed for it on a Trainium2 device from this
package; `gates.json` holds the record of each pass (`docs/trainium.md`).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import json
from pathlib import Path

GATED = "gated"                # passed the device gate from this package; see gates.json
UNQUALIFIED = "unqualified"    # the adapter admits the model, but it has not passed the gate

# One record per model that passed `qualify/gate.py` on a Trainium2 device
GATES: dict[str, dict] = json.loads((Path(__file__).parent / "gates.json").read_text())

SUPPORT: dict[str, dict] = {
    "evo2_7b": {"family": "evo2", "precision": "bfloat16",
        "notes": "NKI linear scan for the long Hyena filters, activation checkpointing, SDPA attention"},
    "evo2_1b": {"family": "evo2", "precision": "bfloat16",
        "notes": "Evo 2 adapter with Transformer Engine FP8 rounding and delayed scaling emulated; first layer by token lookup with the fitted Hopper accumulation"},
    "evo2_7b_base": {"family": "evo2", "precision": "bfloat16",
        "notes": "Evo 2-7B Base; same adapter as Evo 2-1B"},
    "plantcad2_medium": {"family": "caduceus", "precision": "bfloat16",
        "notes": "Mamba2 SSD in PyTorch with float32 state accumulation, replacing mamba_ssm and causal_conv1d"},
    "plantcad2_large": {"family": "caduceus", "precision": "bfloat16",
        "notes": "Same adapter as Medium"},
    "carbon_3b": {"family": "nf4", "backbone_family": "carbon", "precision": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "carbon_8b": {"family": "nf4", "backbone_family": "carbon", "precision": "bfloat16", "nf4_storage": "codes",
        "notes": "NF4 codes kept one byte per weight and expanded per call (dense bfloat16 does not fit one core); execution adapter"},
    "jepa_ntv3_100m": {"family": "nf4", "backbone_family": "hf-transformers", "precision": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; average pooling as a mean; host dropout masks"},
    "ntv3_8m": {"family": "nf4", "backbone_family": "hf-transformers", "precision": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; average pooling as a mean; host dropout masks"},
    "ntv3_100m": {"family": "nf4", "backbone_family": "hf-transformers", "precision": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; average pooling as a mean; host dropout masks"},
    "ntv3_650m": {"family": "nf4", "backbone_family": "hf-transformers", "precision": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; average pooling as a mean; host dropout masks"},
    "ntv3_650m_post": {"family": "nf4", "backbone_family": "hf-transformers", "precision": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; average pooling as a mean; host dropout masks"},
    "mlm_baseline_dm6": {"family": "nf4", "backbone_family": "cnn", "precision": "float32",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "mlm_baseline_hg38": {"family": "nf4", "backbone_family": "cnn", "precision": "float32",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "mlm_baseline_mg1655": {"family": "nf4", "backbone_family": "cnn", "precision": "float32",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "mlm_baseline_mm39": {"family": "nf4", "backbone_family": "cnn", "precision": "float32",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "mlm_baseline_scer": {"family": "nf4", "backbone_family": "cnn", "precision": "float32",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "mlm_baseline_tair10": {"family": "nf4", "backbone_family": "cnn", "precision": "float32",
        "notes": "NF4 weights quantized on the host and held dense; execution adapter"},
    "specieslm_5prime": {"family": "nf4", "backbone_family": "specieslm", "precision": "float32", "arithmetic": "bfloat16",
        "notes": "NF4 weights quantized on the host and held dense; host dropout masks; bfloat16 tolerances"},
    "caduceus_ps": {"family": "caduceus", "precision": "float32",
        "notes": "The PlantCAD2 bridge with the Mamba-1 mixer and its NKI linear recurrence"},
    "argamba_dual": {"family": "gamba", "precision": "float32",
        "notes": "Differentiable NKI linear recurrence, dense static experts, eager attention"},
    "bigamba_dual": {"family": "gamba", "precision": "float32",
        "notes": "Differentiable NKI linear recurrence in place of the Mamba-1 selective scan"},
    "jepa_dnabert2": {"family": "jepa_dnabert2", "precision": "float32",
        "notes": "Per-head matmul attention and host-generated dropout masks; LoRA without NF4 only"},
    "phylogpn": {"family": "phylogpn", "precision": "float32",
        "notes": "Unmodified model; execution adapter only"},
    "plantcad2_small": {"family": "caduceus", "precision": "bfloat16",
        "notes": "Same adapter as Medium"},
    "dnabert2": {"family": "jepa_dnabert2", "precision": "float32",
        "notes": "The encoder files vendored for JEPA-DNABERT2 with the base weights; same adapter"},
    "from_scratch_baseline": {"family": "plain", "precision": "float32",
        "notes": "Unmodified model; execution adapter only"},
    "gpn_brassicales": {"family": "plain", "precision": "bfloat16",
        "notes": "Unmodified model; execution adapter only"},
    "marindna_m5_1": {"family": "plain", "precision": "float32",
        "notes": "Unmodified model; execution adapter only"},
    "alphagenome": {"family": "alphagenome", "precision": "float32",
        "notes": "Max pooling as a fold over the window and the weight variance written out"},
}

# Models in configs/backbones/ with no Trainium adapter, and why
NO_ADAPTER: dict[str, str] = {
    "glm2_150m": "gLM2 tokenizes an element marker alongside the nucleotides, so the adapter "
        "would have to carry its own token budget through the collator; not ported yet",
    "glm2_650m": "gLM2 tokenizes an element marker alongside the nucleotides, so the adapter "
        "would have to carry its own token budget through the collator; not ported yet",
}

for _alias, _entry in SUPPORT.items():
    _entry["status"] = GATED if _alias in GATES else UNQUALIFIED


def require_native_stack() -> dict:
    """ Check for native TorchNeuron (not the XLA package) and return its versions """

    import torch

    try:
        import torch_neuronx
    except ImportError as error:
        raise RuntimeError("--device neuron needs native TorchNeuron (torch_neuronx), which is only "
            "available on AWS Trainium instances") from error

    missing_list = [name for name in ("synchronize", "get_fallback_ops", "wrap_nki") if not hasattr(torch_neuronx, name)]

    if missing_list or torch._C._get_privateuse1_backend_name() != "neuron":
        raise RuntimeError(f"Native TorchNeuron is required; this torch_neuronx lacks {missing_list}")

    return {"torch": torch.__version__, "torch_neuronx": torch_neuronx.__version__}


def supported(alias: str) -> dict:
    """ Return the support record for a model, or raise with the list of supported models """

    if alias in NO_ADAPTER:
        raise ValueError(f"{alias} has no Trainium adapter: {NO_ADAPTER[alias]}")

    if alias not in SUPPORT:
        raise ValueError(f"{alias} has no Trainium adapter. Supported models: {', '.join(sorted(SUPPORT))}")

    return SUPPORT[alias]


@contextmanager
def _gamba_models() -> Iterator[None]:
    """ Register the native ArGamba and BiGamba backbones for the duration of the block """

    import reporter.models as models
    from reporter.trainium.gamba import adapters

    original_dict = dict(models.FAMILY_TO_BACKBONE)

    for native in (adapters.NativeArGamba, adapters.NativeBiGamba):
        models.FAMILY_TO_BACKBONE[native.FAMILY] = native

    try:
        yield
    finally:
        models.FAMILY_TO_BACKBONE.clear()
        models.FAMILY_TO_BACKBONE.update(original_dict)


@contextmanager
def _jepa_attention() -> Iterator[None]:
    """ Use the vendored DNABERT-2 encoder with per-head matmul attention for the duration of the block """

    import reporter.models as models
    from reporter.trainium.jepa_dnabert2 import safe_jepa_attention
    from reporter.trainium.jepa_dnabert2.dnabert2 import NativeDNABERT2

    original = models.FAMILY_TO_BACKBONE["dnabert2"]
    models.FAMILY_TO_BACKBONE["dnabert2"] = NativeDNABERT2
    safe_jepa_attention.install()

    try:
        yield
    finally:
        safe_jepa_attention.uninstall()
        models.FAMILY_TO_BACKBONE["dnabert2"] = original


@contextmanager
def session(alias: str, *, device: str = "neuron", telemetry: str | None = None) -> Iterator[dict]:
    """
    Install the model and execution adapters for one model, for the duration of a run

    `device="cpu"` installs only the adapter's model, with its host kernels, and needs no
    Neuron stack. The device gate uses it to compute the reference that the device run
    must reproduce. `telemetry` is an optional path that receives the time of each
    completed optimizer step (Evo 2, PlantCAD2 and PhyloGPN adapters only).
    """

    record = supported(alias)
    family = record["family"]

    if device not in ("neuron", "cpu"):
        raise ValueError(f"Trainium sessions run on neuron or cpu, not {device!r}")

    if device == "cpu":
        from reporter.trainium.head import neuron_cnn_head

        if family == "evo2":
            from reporter.trainium.execution.evo2 import model_adapter

            with model_adapter(alias, "cpu"):
                yield {}

        elif family == "caduceus":
            from reporter.trainium.execution.caduceus import model_adapter

            with model_adapter(alias, "cpu"):
                yield {}

        elif family == "gamba":
            with _gamba_models(), neuron_cnn_head():
                yield {}

        elif family == "jepa_dnabert2":
            with _jepa_attention(), neuron_cnn_head():
                yield {}

        elif family in ("phylogpn", "plain"):
            with neuron_cnn_head():
                yield {}

        elif family == "alphagenome":
            from reporter.trainium.alphagenome import alphagenome_kernels

            with alphagenome_kernels(), neuron_cnn_head():
                yield {}

        elif family == "nf4":
            from reporter.trainium.nf4 import nf4_models

            with nf4_models(record["backbone_family"], record.get("nf4_storage", "dense")), neuron_cnn_head():
                yield {}

        else:
            raise AssertionError(f"Unhandled Trainium family {family!r}")

        return

    versions = require_native_stack()

    if family == "evo2":
        from reporter.trainium.execution.evo2 import execution_adapter, model_adapter

        with model_adapter(alias, "neuron"), execution_adapter(telemetry):
            yield versions

    elif family == "caduceus":
        from reporter.trainium.execution.caduceus import execution_adapter, model_adapter

        with model_adapter(alias, "neuron"), execution_adapter(telemetry):
            yield versions

    elif family == "gamba":
        from reporter.trainium.common.reversal import native_reversals
        from reporter.trainium.execution.gamba import execution

        # The compiler takes over ten minutes per shape on a plain sequence flip
        with _gamba_models(), native_reversals(), execution(compiled=False, foreach=True):
            yield versions

    elif family == "jepa_dnabert2":
        from reporter.trainium.execution.jepa_dnabert2 import execution

        with _jepa_attention(), execution(compiled=False, foreach=True):
            yield versions

    elif family == "phylogpn":
        from reporter.trainium.execution.phylogpn import execution

        with execution(telemetry, compiled=False, foreach=False):
            yield versions

    elif family == "plain":
        from reporter.trainium.execution.plain import execution

        with execution(telemetry):
            yield versions

    elif family == "alphagenome":
        from reporter.trainium.alphagenome import alphagenome_kernels
        from reporter.trainium.execution.plain import execution

        with alphagenome_kernels(), execution(telemetry):
            yield versions

    elif family == "nf4":
        from reporter.trainium.execution.plain import execution
        from reporter.trainium.nf4 import nf4_models

        from reporter.trainium.common import host_dropout

        with nf4_models(record["backbone_family"], record.get("nf4_storage", "dense")), execution(telemetry), host_dropout.functional():
            yield versions

    else:
        raise AssertionError(f"Unhandled Trainium family {family!r}")
