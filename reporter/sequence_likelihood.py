"""
Per-position nucleotide log-likelihoods for the benchmark's pretrained genomic LMs

`reporter/models/*.py` loads each backbone as a trunk and discards its language-model head, because the
MPRA pipeline only ever needs hidden states. This module does the opposite: it keeps the head and
exposes one uniform call, `SequenceScorer.log_probs(seq_list) -> (B, L_out, 4)`, so an oligo's
sequence likelihood can be computed the same way across families.

Two conventions worth stating up front, because both differ from `scripts/zero_shot_vep.py`:

Probabilities are renormalized over the four ACGT channels rather than the model's full vocabulary.
The transformer families put some mass on mask/pad/N tokens and the amount differs per checkpoint,
so full-vocab probabilities are not comparable across the panel; renormalizing puts every family on
the same 4-outcome footing. `zero_shot_vep.py` does not renormalize and is right not to -- it only
ever takes a ref-minus-alt difference, which is invariant to the normalizer.

That makes a perplexity of 4 the uniform-distribution value, NOT a ceiling: a model that is
confidently wrong scores above 4, which is the expected reading for an out-of-domain checkpoint
(mlm-baseline-mg1655 on Arabidopsis oligos lands near 4.7). Only the floor of 1 is a real bound,
and approaching it means the model is reading the base off its own input rather than predicting it.

`L_out` is shorter than the input for the valid-convolution families. `crop_offset` gives the
number of positions trimmed per side, so input position `i` is output position `i - crop_offset`.

One family is not masked at all. MarinDNA is a left-to-right decoder, so `CausalLMScorer`
estimates `P(x_i | x_{<i})` by shifting the logits one position instead of writing a mask token,
and reports `supports_masking = False`. The estimand genuinely differs from the masked families':
it conditions on the left flank only, which raises entropy, most sharply near the start of a
sequence. That is the objective talking, not the checkpoint, and it is worth saying out loud
wherever a causal model's entropy sits beside a masked model's.

The loaders here mirror `zero_shot_vep.py`'s (`load_cnn_head_model`, `load_phylogpn`,
`load_gpn_mlm`, `load_caduceus_mlm`, `load_ntv3_mlm`); that script predates this module and should
be migrated onto it rather than the two drifting apart.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

REPO = Path(__file__).resolve().parent.parent

ACGT_LIST = ["A", "C", "G", "T"]
ACGT_TO_IDX = {base: idx for idx, base in enumerate(ACGT_LIST)}

# The songlab CNN alphabet, shared by the MLM baselines and PhyloGPN: A=0,C=1,G=2,T=3,N=4,pad=5.
CNN_ALPHABET = "ACGTN-"
CNN_BASE_TO_IDX = {base: idx for idx, base in enumerate(CNN_ALPHABET)}
CNN_MASK_TOKEN = CNN_BASE_TO_IDX["-"]

# Valid-convolution receptive fields, from config.yaml `context_size` / the architecture notes in
# zero_shot_vep.py. A window of `2 * crop_offset + 1` collapses to exactly one output position.
CNN_CROP_OFFSET = 774
PHYLOGPN_CROP_OFFSET = 240


class UnsupportedBackboneError(RuntimeError):
    """ Raised when a backbone has no usable per-position nucleotide estimator """


class SequenceScorer(ABC):
    """
    One pretrained genomic LM, exposed as a per-position ACGT log-probability function

    `crop_offset` is the number of positions the model trims per side (0 for length-preserving
    models). `supports_masking` is False for the conservation-style heads, which have no mask token
    and are scored with the base visible by design.
    """

    crop_offset: int = 0
    supports_masking: bool = True

    @abstractmethod
    def _forward_log_probs(self, token_array: np.ndarray) -> Tensor:
        """ Raw per-position ACGT log-probs for an already-tokenized (B, L) batch """

    @abstractmethod
    def _encode(self, seq_list: list[str]) -> np.ndarray:
        """ Encode equal-length sequences to a (B, L) integer token array """

    @property
    @abstractmethod
    def mask_token_id(self) -> int:
        """ Token id that hides a position from the model """

    def log_probs(self, seq_list: list[str]) -> np.ndarray:
        """ (B, L_out, 4) ACGT log-probs, renormalized over the four channels """

        length_set = {len(seq) for seq in seq_list}
        assert len(length_set) == 1, f"log_probs needs equal-length sequences, got {sorted(length_set)}"

        return self._forward_log_probs(self._encode(seq_list)).cpu().numpy()

    def masked_log_probs(self, seq_list: list[str], stride: int) -> np.ndarray:
        """
        (B, L_out, 4) log-probs where every position was hidden when it was scored

        Costs `stride` forward passes. Pass `j` masks every position congruent to `j` modulo
        `stride` and keeps the log-probs only at those positions, so each position is read from a
        pass in which the model could not see its own base. Positions sharing a receptive field are
        co-masked, which corrupts context at a rate of `1 / stride`; a stride near 8 puts that at
        the ~15% masking rate these models were pretrained under.
        """

        assert self.supports_masking, f"{type(self).__name__} has no mask token; score it unmasked"
        assert stride >= 1, f"stride must be positive, got {stride}"

        token_array = self._encode(seq_list)
        input_length = token_array.shape[1]
        output = None

        for offset in range(stride):
            masked_array = token_array.copy()
            input_pos_array = np.arange(offset, input_length, stride)
            masked_array[:, input_pos_array] = self.mask_token_id
            pass_log_probs = self._forward_log_probs(masked_array).cpu().numpy()

            if output is None:
                output = np.full_like(pass_log_probs, np.nan)

            output_pos_array = input_pos_array - self.crop_offset
            keep_array = output_pos_array[(output_pos_array >= 0) & (output_pos_array < output.shape[1])]
            output[:, keep_array, :] = pass_log_probs[:, keep_array, :]

        assert output is not None

        return output

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        """ Genomic flank per side needed to score every position of an oligo of this length """

        return (self.crop_offset, self.crop_offset)


class WindowScorer(SequenceScorer):
    """
    Base for length-preserving models that must be fed a fixed-size window

    The flank fills the window around the oligo, splitting the remainder evenly with the odd base
    going right -- the same convention `reporter/training/run.py` uses, so the model sees at scoring time
    the window it saw at fine-tuning time.
    """

    crop_offset = 0
    window: int

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Must stay identical to the trunk backbones' `flank_size` (reporter/models/ntv3.py,
        # gpn.py, caduceus.py): the extra bp of an odd total goes to the read-frame right, and an
        # oligo at or above the window gets no flank at all. A divergence here would score the
        # oligo in a different window than the one it was fine-tuned in.
        total_flank = self.window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        return (total_flank // 2, (total_flank + 1) // 2)


def _log_softmax_over_acgt(logits: Tensor) -> Tensor:
    """ Renormalize (B, L, 4) ACGT logits into log-probabilities """

    assert logits.shape[-1] == len(ACGT_LIST), f"expected 4 ACGT channels, got {logits.shape[-1]}"

    return torch.log_softmax(logits.float(), dim=-1)


class CNNHeadScorer(SequenceScorer):
    """
    songlab CNN masked LMs (`mlm-baseline-*`), rebuilt with the per-allele head

    `reporter/models/cnn.py:load_gated_cnn` drops the head to expose the trunk; here we keep it, so the
    forward returns `(B, L - 2 * crop_offset, 4)` ACGT logits directly.
    """

    crop_offset = CNN_CROP_OFFSET

    def __init__(self, huggingface_id: str, device: str, revision: str | None = None) -> None:
        self.device = device
        self.model = _load_cnn_with_head(huggingface_id, device, revision)

    @property
    def mask_token_id(self) -> int:
        return CNN_MASK_TOKEN

    def _encode(self, seq_list: list[str]) -> np.ndarray:
        unknown_idx = CNN_BASE_TO_IDX["N"]

        return np.array([[CNN_BASE_TO_IDX.get(base, unknown_idx) for base in seq.upper()]
            for seq in seq_list], dtype=np.int64)

    def _forward_log_probs(self, token_array: np.ndarray) -> Tensor:
        batch = torch.tensor(token_array, dtype=torch.long, device=self.device)

        with torch.no_grad():
            output = self.model(batch)

        expected_length = token_array.shape[1] - 2 * self.crop_offset
        assert output.shape[1] == expected_length, (
            f"valid-conv output is {output.shape[1]} positions, expected {expected_length}: the "
            f"input window does not match the {2 * self.crop_offset + 1} bp receptive field")

        return _log_softmax_over_acgt(output)


class PhyloGPNScorer(SequenceScorer):
    """
    PhyloGPN v1's F81 head, whose forward returns a dict of four per-nucleotide tracks

    Indexed by base letter rather than channel order, because the head returns
    `{"A": (B, L), "C": ..., "G": ..., "T": ...}` and assumes no ordering.

    Caveat worth carrying into interpretation: these tracks parameterize a cross-species
    substitution model, not a reconstruction distribution over the human base, so the softmax below
    is a conservation-derived pseudo-likelihood rather than a masked-LM likelihood. It is on a
    different footing from the MLM families and should not be pooled with them uncritically. The
    model is scored with the base visible, which is its intended protocol -- the training objective
    conditions on the human allele, so there is no leakage to mask away.
    """

    crop_offset = PHYLOGPN_CROP_OFFSET
    supports_masking = False

    def __init__(self, huggingface_id: str, device: str, revision: str | None = None) -> None:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_class = get_class_from_dynamic_module("modeling_phylogpn.PhyloGPNModel",
            huggingface_id, revision=revision)

        # The checkpoint targets transformers 4.x and never calls `post_init()`, so 5.x dies on the
        # missing attribute. An empty mapping is correct: a ByteNet CNN ties no weights.
        if not hasattr(model_class, "all_tied_weights_keys"):
            model_class.all_tied_weights_keys = {}

        self.device = device
        self.model = model_class.from_pretrained(huggingface_id, revision=revision).eval().to(device)

    @property
    def mask_token_id(self) -> int:
        raise NotImplementedError("PhyloGPN has no mask token; it is scored with the base visible")

    def _encode(self, seq_list: list[str]) -> np.ndarray:
        unknown_idx = CNN_BASE_TO_IDX["N"]

        return np.array([[CNN_BASE_TO_IDX.get(base, unknown_idx) for base in seq.upper()]
            for seq in seq_list], dtype=np.int64)

    def _forward_log_probs(self, token_array: np.ndarray) -> Tensor:
        batch = torch.tensor(token_array, dtype=torch.long, device=self.device)

        with torch.no_grad():
            output = self.model(batch)

        assert isinstance(output, dict), f"expected a dict of ACGT tracks, got {type(output)}"
        assert set(output) == set(ACGT_LIST), f"expected A/C/G/T tracks, got {sorted(output)}"

        logits = torch.stack([output[base].float() for base in ACGT_LIST], dim=-1)
        expected_length = token_array.shape[1] - 2 * self.crop_offset
        assert logits.shape[1] == expected_length, (
            f"valid-conv output is {logits.shape[1]} positions, expected {expected_length}")

        return _log_softmax_over_acgt(logits)


class HuggingFaceMLMScorer(WindowScorer):
    """
    Shared body for the HF masked LMs: one token per nucleotide, no special tokens

    Subclasses supply the loaded model, the tokenizer, and how a bare base maps to a token id --
    the one place the families genuinely disagree.
    """

    def __init__(self, model: Any, tokenizer: Any, device: str, window: int) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.window = window
        self.acgt_token_id_list = [self._base_token_id(base) for base in ACGT_LIST]

        assert tokenizer.unk_token_id not in self.acgt_token_id_list, (
            f"ACGT missing from vocab: {dict(zip(ACGT_LIST, self.acgt_token_id_list, strict=True))}")
        assert len(set(self.acgt_token_id_list)) == len(ACGT_LIST), (
            f"ACGT ids not distinct: {dict(zip(ACGT_LIST, self.acgt_token_id_list, strict=True))}")

    @abstractmethod
    def _base_token_id(self, base: str) -> int:
        """ Token id for a single nucleotide """

    def _prepare(self, seq: str) -> str:
        return seq.upper()

    @property
    def mask_token_id(self) -> int:
        mask_id = self.tokenizer.mask_token_id
        assert mask_id is not None, f"{type(self).__name__} tokenizer exposes no mask token"

        return mask_id

    def _forward_kwargs(self, batch: Tensor) -> dict[str, Any]:
        return {"input_ids": batch}

    def _encode(self, seq_list: list[str]) -> np.ndarray:
        row_list = []

        for seq in seq_list:
            token_id_list = self.tokenizer(self._prepare(seq), add_special_tokens=False)["input_ids"]
            assert len(token_id_list) == len(seq), (
                f"tokenizer emitted {len(token_id_list)} tokens for {len(seq)} nucleotides; this "
                f"backend assumes one token per base")
            row_list.append(token_id_list)

        return np.array(row_list, dtype=np.int64)

    def _forward_log_probs(self, token_array: np.ndarray) -> Tensor:
        batch = torch.tensor(token_array, dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(**self._forward_kwargs(batch)).logits

        return _log_softmax_over_acgt(logits[:, :, self.acgt_token_id_list])


class GPNScorer(HuggingFaceMLMScorer):
    """
    GPN masked LMs. Input must be lowercased -- the tokenizer's vocab is lowercase.

    `gpn-promoter` is deliberately unsupported: config.yaml flags that checkpoint as producing
    input-independent output, so its log-probs are a frozen marginal, not a conditional.
    """

    def _base_token_id(self, base: str) -> int:
        return self.tokenizer.convert_tokens_to_ids(base.lower())

    def _prepare(self, seq: str) -> str:
        return seq.lower()


class CaduceusScorer(HuggingFaceMLMScorer):
    """
    Caduceus / PlantCAD2 bidirectional Mamba masked LMs

    Allele ids come from how the tokenizer ENCODES a base, not from `convert_tokens_to_ids`: vocab
    case differs across the family (caduceus-ps uppercase, PlantCAD2 lowercase), and looking up "A"
    directly returns <unk> for PlantCAD2, which would collapse all four channels together.

    No reverse-complement averaging: RC parameter sharing makes these equivariant by construction,
    so averaging strands returns the forward score at twice the cost.
    """

    def _base_token_id(self, base: str) -> int:
        return self.tokenizer(base, add_special_tokens=False)["input_ids"][0]


class NTv3Scorer(HuggingFaceMLMScorer):
    """
    NTv3 `_pre` masked LMs (uppercase single-nucleotide vocab)

    Forward strand only. The VEP protocol averages over both strands, but that doubles an already
    expensive forward at NTv3's 32768 bp native window, and a sequence perplexity has no
    ref-vs-alt asymmetry for strand averaging to stabilize.

    Only the `_pre` checkpoints are eligible: `_post`'s nucleotide head drifted to near chance
    during track fine-tuning, and the JEPA variant's head was inherited rather than trained.
    """

    def __init__(self, model: Any, tokenizer: Any, device: str, window: int, species_ids: Any) -> None:
        self.species_ids = species_ids
        super().__init__(model, tokenizer, device, window)

    def _base_token_id(self, base: str) -> int:
        return self.tokenizer.convert_tokens_to_ids(base)

    def _forward_kwargs(self, batch: Tensor) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"input_ids": batch}

        if self.species_ids is not None:
            kwargs["species_ids"] = self.species_ids.reshape(1, -1).expand(batch.shape[0], -1)

        return kwargs


class CausalLMScorer(WindowScorer):
    """
    Left-to-right decoder LMs, where a position is hidden by the architecture rather than by a mask

    The first non-masked-LM backend here. Every other scorer estimates `P(x_i | x_{-i})` by writing
    a mask token at position `i`; a causal LM gives `P(x_i | x_{<i})` directly, because position
    `i`'s logits are computed before its own base is read. So `supports_masking` is False -- not
    because the estimate leaks (it cannot), but because `masked_log_probs` would be a no-op that
    costs `stride` redundant forwards.

    The two estimands are NOT the same quantity, and the difference matters when reading a causal
    model's entropy beside a masked model's. A masked LM conditions on both flanks; this conditions
    on the left flank only, which is strictly less context and drives the entropy up, most sharply
    at the start of the sequence where there is almost nothing to condition on. That is a property
    of the objective, not a deficiency of the checkpoint.

    Subclasses supply the loaded model plus the token ids for `[BOS]` and the four bases. The
    convention here is that `_encode` prepends `[BOS]`, so `L + 1` tokens carry `L` nucleotides and
    token `i + 1` holds base `i`; the logits are shifted by one on the way out so the returned
    array is nucleotide-aligned at `(B, L, 4)`.
    """

    crop_offset = 0
    supports_masking = False

    def __init__(
        self,
        model: Any,
        device: str,
        window: int,
        bos_token_id: int,
        base_to_token_id: dict[str, int],
        unk_token_id: int,
    ) -> None:
        self.model = model
        self.device = device
        self.window = window
        self.bos_token_id = bos_token_id
        self.base_to_token_id = base_to_token_id
        self.unk_token_id = unk_token_id
        self.acgt_token_id_list = [base_to_token_id[base] for base in ACGT_LIST]

        assert len(set(self.acgt_token_id_list)) == len(ACGT_LIST), (
            f"ACGT ids not distinct: {dict(zip(ACGT_LIST, self.acgt_token_id_list, strict=True))}")
        assert unk_token_id not in self.acgt_token_id_list, (
            f"ACGT collides with the unknown token: {self.acgt_token_id_list}")

    @property
    def mask_token_id(self) -> int:
        raise UnsupportedBackboneError(
            f"{type(self).__name__} is a causal LM with no mask token; its log-probs already "
            f"condition only on the left context, so score it unmasked")

    def _encode(self, seq_list: list[str]) -> np.ndarray:
        row_list = []

        for seq in seq_list:
            row_list.append(
                [self.bos_token_id]
                + [self.base_to_token_id.get(char, self.unk_token_id) for char in seq.upper()]
            )

        return np.array(row_list, dtype=np.int64)

    def _forward_log_probs(self, token_array: np.ndarray) -> Tensor:
        batch = torch.tensor(token_array, dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(input_ids=batch).logits

        # Position `t` predicts token `t + 1`, and token `i + 1` is base `i`, so dropping the last
        # column leaves one row per nucleotide in order.
        shifted = logits[:, :-1, :]

        assert shifted.shape[1] == token_array.shape[1] - 1, (
            f"causal shift gave {shifted.shape[1]} positions for {token_array.shape[1]} tokens")

        return _log_softmax_over_acgt(shifted[:, :, self.acgt_token_id_list])


class MarinDNAScorer(CausalLMScorer):
    """
    MarinDNA m5.1: a 1.12B Qwen3 decoder over a lowercase single-nucleotide vocab

    Token ids come from the checkpoint's own tokenizer rather than from the hard-coded table in
    `models/marindna.py`, so a re-uploaded vocab is caught here instead of silently permuting the
    four channels. The window is 255 bases beside `[BOS]` -- by far the shortest in the panel, so
    `WindowScorer.flank_size` hands back only a few bp per side.
    """

    def __init__(self, model: Any, tokenizer: Any, device: str, window: int) -> None:
        bos_token_id = tokenizer.bos_token_id
        assert bos_token_id is not None, "MarinDNA's tokenizer exposes no [BOS]"

        unk_token_id = tokenizer.unk_token_id
        assert unk_token_id is not None, "MarinDNA's tokenizer exposes no [UNK]"

        # The vocab is lowercase; look each base up as the tokenizer encodes it rather than by
        # `convert_tokens_to_ids("A")`, which returns [UNK] and would collapse all four channels.
        base_to_token_id = {}

        for base in ACGT_LIST:
            token_id_list = tokenizer(base.lower(), add_special_tokens=False)["input_ids"]
            assert len(token_id_list) == 1, f"base {base} tokenized to {len(token_id_list)} tokens"
            base_to_token_id[base] = int(token_id_list[0])

        super().__init__(model, device, window, int(bos_token_id), base_to_token_id,
            int(unk_token_id))


def _load_cnn_with_head(huggingface_id: str, device: str, revision: str | None = None) -> torch.nn.Module:
    """
    Rebuild a songlab CNN WITH its per-allele head, which `load_gated_cnn` drops

    The repos disagree on config keys (`kernel_sizes` list versus `kernel_size` plus an explicit
    `num_blocks_per_stack`), so the config is normalized and then filtered to the constructor
    signature.
    """

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    model_py = hf_hub_download(huggingface_id, "model.py", revision=revision)
    config = json.loads(Path(hf_hub_download(huggingface_id, "config.json", revision=revision)).read_text())
    weights_path = hf_hub_download(huggingface_id, "model.safetensors", revision=revision)

    spec = importlib.util.spec_from_file_location("_sequence_likelihood_cnn", model_py)
    assert spec is not None and spec.loader is not None, f"could not load module spec from {model_py!r}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import inspect

    if "kernel_sizes" in config and "kernel_size" not in config:
        config["kernel_size"] = config["kernel_sizes"]

    if "num_blocks_per_stack" not in config and isinstance(config.get("kernel_size"), list):
        config["num_blocks_per_stack"] = len(config["kernel_size"])

    accepted_key_set = {name for name in inspect.signature(module.CNN.__init__).parameters if name != "self"}
    model = module.CNN(**{key: value for key, value in config.items() if key in accepted_key_set})
    model.load_state_dict(load_file(weights_path), strict=False)
    model.eval()
    model.to(device)

    return model


def check_supported(alias: str, backbone_block: dict[str, Any]) -> None:
    """
    Raise `UnsupportedBackboneError` if this alias has no usable per-position nucleotide estimator

    Split out from `build_scorer` so a caller can enumerate the eligible roster without downloading
    a checkpoint, and so the eligibility rules live in exactly one place.
    """

    family = backbone_block.get("family")
    huggingface_id = backbone_block.get("huggingface_id", alias)

    if alias == "gpn-promoter":
        raise UnsupportedBackboneError(
            "the gpn-promoter checkpoint produces input-independent output (see config.yaml), so "
            "its log-probs are a frozen marginal rather than a conditional")

    if family == "specieslm":
        raise UnsupportedBackboneError(
            f"{family} tokenizes multi-base units (stride-1 6-mers / BPE), so no single token "
            f"isolates one nucleotide")

    # `state_dict_override` means the alias borrows another repo purely as an architecture source
    # and overlays its real weights (the JEPA continual-pretraining variants). Loading it by
    # `huggingface_id` here would score the ARCHITECTURE SOURCE's weights and label them with this
    # alias. Separately, the JEPA objective carries no masked-LM loss, so the nucleotide head those
    # checkpoints ship was inherited rather than trained -- scoring through it would measure the
    # leftover pretrained head. Excluded on both counts.
    if backbone_block.get("state_dict_override"):
        raise UnsupportedBackboneError(
            f"{alias} overlays its weights onto a borrowed architecture (`state_dict_override`), so "
            f"loading it by huggingface_id would score the architecture source instead")

    if family == "cnn" and not alias.startswith("mlm-baseline"):
        raise UnsupportedBackboneError(
            f"{alias} is a `cnn` distillation, not a masked LM; only mlm-baseline-* has a "
            f"nucleotide head with likelihood polarity")

    if family == "hf-transformers" and not huggingface_id.endswith("_pre"):
        raise UnsupportedBackboneError(
            f"{alias} is not an NTv3 `_pre` checkpoint; the post checkpoint's nucleotide head "
            f"drifted to near chance during track fine-tuning (see scripts/zero_shot_vep.py)")

    if family not in ("cnn", "phylogpn", "gpn", "caduceus", "hf-transformers", "marindna"):
        raise UnsupportedBackboneError(
            f"no sequence-likelihood backend for family {family!r} (alias {alias!r})")


def build_scorer(alias: str, backbone_block: dict[str, Any], device: str) -> SequenceScorer:
    """
    Construct the scorer for a config.yaml backbone alias

    Raises `UnsupportedBackboneError` for aliases with no usable single-base estimator, so a caller
    can skip them by name rather than by guessing at the exception type.
    """

    check_supported(alias, backbone_block)

    family = backbone_block.get("family")
    huggingface_id = backbone_block.get("huggingface_id", alias)
    revision = backbone_block.get("revision")

    if family == "cnn":
        return CNNHeadScorer(huggingface_id, device, revision)

    if family == "phylogpn":
        return PhyloGPNScorer(huggingface_id, device, revision)

    if family == "gpn":
        import gpn.model  # noqa: F401 -- registers the ConvNet arch with transformers

        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gonzalobenegas/tokenizer-dna-mlm")
        model = AutoModelForMaskedLM.from_pretrained(huggingface_id).eval().to(device)

        return GPNScorer(model, tokenizer, device, int(backbone_block["context_size"]))

    if family == "marindna":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(huggingface_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            huggingface_id, revision=revision, dtype=torch.float32,
        ).eval().to(device)

        return MarinDNAScorer(model, tokenizer, device, int(backbone_block["context_size"]))

    if family == "caduceus":
        assert device.startswith("cuda"), "Caduceus needs mamba_ssm + causal_conv1d, which are CUDA-only"

        sys.path.insert(0, str(REPO))
        import reporter.models._mamba_compat  # noqa: F401 -- must precede any trust_remote_code mamba_ssm import

        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(huggingface_id, trust_remote_code=True)
        tokenizer.padding_side = "right"
        model = AutoModelForMaskedLM.from_pretrained(huggingface_id, trust_remote_code=True).eval().to(device)

        return CaduceusScorer(model, tokenizer, device, int(backbone_block["context_size"]))

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(huggingface_id, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(huggingface_id, trust_remote_code=True,
        torch_dtype=torch.float32).eval().to(device)

    return NTv3Scorer(model, tokenizer, device, int(backbone_block["context_size"]), None)
