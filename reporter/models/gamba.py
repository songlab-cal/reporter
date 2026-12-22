"""
Paper models: ArGamba-dual and BiGamba-dual (`argamba_dual`, `bigamba_dual`)

Gamba -- genome state-space (Mamba) LMs from Consens et al. (microsoft/gamba), trained with a
composed sequence + evolutionary-rate objective. Both halves of the family are wired here: the
bidirectional masked variant BiGamba (`micanonsens/bigamba-dual-step44000`, a `CaduceusHFModel`,
family `gamba`) and the autoregressive variant ArGamba (`micanonsens/argamba-dual-step44000`,
a Jamba trunk, family `argamba`). They are separate architectures sharing one tokenizer
alphabet, so the loaders are separate and `make_gamba_tokenizer` is shared.

The upstream modeling code targets transformers ~4.x and `mamba_ssm` 2.2.x, which do not load
under our transformers 5 env, so `modeling_bigamba.py` is VENDORED (see
`models/vendored/bigamba/`) with the mamba_ssm imports hardened (the `_mamba_compat` shim,
applied at the top of `models/__init__`, aliases the generation-output classes transformers 5
removed; a torch-native RMSNorm fallback covers a flaky triton import). We load the vendored
class directly rather than via `trust_remote_code`.

Character-level over the fixed 12-symbol alphabet `GATCN!#*@_()` (index = position), so the
tokenizer is a trivial hand-built char map -- the shipped fast tokenizer cannot instantiate
under transformers 5. The forward returns a dict: `representation` (B, L, d_model) is the
per-position hidden state used for the MPRA head; `logits` (masked-LM) and `scaling_logits`
(the evolutionary-rate head) are ignored here.

NOTE: `mamba_ssm` / `causal_conv1d` need a CUDA+triton runtime, so this backbone loads and runs
only on a GPU. Config-level unit tests run on CPU.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

import reporter.models._mamba_compat  # noqa: F401 -- must precede any mamba_ssm import (redundant with package init)
from reporter.models import (
    Backbone,
    register_backbone,
    reset_backbone_weights,
    resolve_backbone,
)

# The BiGamba tokenizer alphabet (from the checkpoint's tokenizer_config.json); token id = index.
GAMBA_ALPHABET = "GATCN!#*@_()"
GAMBA_CHAR_TO_ID = {char: idx for idx, char in enumerate(GAMBA_ALPHABET)}
# Right-pad with N (a neutral in-vocabulary base); the collator's central_mask excludes padding
# from the pooled oligo positions, so the pad symbol only needs to be a valid, benign token id.
GAMBA_PAD_ID = GAMBA_CHAR_TO_ID["N"]


def make_gamba_tokenizer() -> Any:
    """
    Hand-built char tokenizer matching the collator protocol
    `(seqs, *, max_length=None) -> LongTensor[B, L]` with a `.pad_token_idx`.

    One token per nucleotide, uppercased, mapped through `GAMBA_CHAR_TO_ID` (unknown chars ->
    N). Right-padded to the batch's longest sequence so nucleotide `i` lands at position `i`,
    matching how the collator builds `central_mask`. No special tokens are added.
    """

    def tokenize(seqs: list[str], *, max_length: int | None = None) -> Tensor:
        rows = []

        for seq in seqs:
            seq = seq.upper()

            if max_length is not None:
                seq = seq[:max_length]

            rows.append([GAMBA_CHAR_TO_ID.get(char, GAMBA_PAD_ID) for char in seq])

        width = max(len(row) for row in rows)
        padded = [row + [GAMBA_PAD_ID] * (width - len(row)) for row in rows]

        return torch.tensor(padded, dtype=torch.long)

    tokenize.pad_token_idx = GAMBA_PAD_ID

    return tokenize


@register_backbone
class GambaBackbone(Backbone):
    """ BiGamba: bidirectional Mamba genome LM with a composed sequence + evolutionary-rate objective. """

    FAMILY = "gamba"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from reporter.models.vendored.bigamba import CaduceusHFConfig, CaduceusHFModel

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        load_dtype: torch.dtype | None = dtype

        # Never 4-bit quantize a Mamba model: mamba_ssm's non-fused forward does a manual
        # weight matmul that a packed bitsandbytes 4-bit weight breaks (see CaduceusBackbone).
        quantize = False

        if random_init:
            load_dtype = torch.float32

        # bf16 autocast on CPU doesn't cover every op; load fp32 off-GPU (Gamba needs a GPU
        # anyway -- mamba_ssm/triton -- so this is a defensive default for CPU config tests).
        if not torch.cuda.is_available():
            load_dtype = torch.float32

        config = CaduceusHFConfig.from_pretrained(huggingface_id, revision=revision)
        kwargs: dict = {"config": config}

        if revision is not None:
            kwargs["revision"] = revision

        if load_dtype is not None:
            kwargs["dtype"] = load_dtype

        module = CaduceusHFModel.from_pretrained(huggingface_id, **kwargs)

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        self.tokenizer = make_gamba_tokenizer()

        d_model = int(getattr(config, "d_model", None) or getattr(config, "hidden_size"))
        # BiGamba's `representation` output is d_model wide (rcps is off, so no fwd/RC doubling).
        self.embedding_dim = d_model
        self._context_window = int(block.get("context_size", 0))

        import logging

        logging.getLogger(__name__).info(
            "Gamba loaded: %s d_model=%d -> embedding_dim=%d", huggingface_id, d_model, self.embedding_dim
        )

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): max-fill the context window with genomic flank, splitting
        # the total as evenly as possible with the odd bp going right (the Caduceus/NTv3 pattern).
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        return (total_flank // 2, (total_flank + 1) // 2)

    def hidden_states(
        self, module: Any, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Per-position hidden states `(B, L, d_model)` at nucleotide resolution. BiGamba's forward
        returns a dict; `representation` is the trunk state (the `logits`/`scaling_logits` heads
        are ignored). Mamba takes no attention mask -- padding is dropped downstream by the
        collator's central_mask.
        """

        del attention_mask

        out = module(input_ids=input_ids)
        hidden = out["representation"] if isinstance(out, dict) else out.representation

        assert hidden.shape[-1] == self.embedding_dim, (
            f"Gamba hidden width {tuple(hidden.shape)} last dim != embedding_dim "
            f"{self.embedding_dim} (input_ids {tuple(input_ids.shape)})"
        )

        return hidden


@register_backbone
class ArGambaBackbone(Backbone):
    """ ArGamba: autoregressive Jamba genome LM, the causal half of the Gamba family. """

    FAMILY = "argamba"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        from reporter.models.vendored.argamba import load_argamba

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        load_dtype: torch.dtype | None = dtype

        # Never 4-bit quantize a Mamba model: the non-fused scan does a manual weight matmul that
        # a packed bitsandbytes 4-bit weight breaks (same reason as BiGamba and Caduceus).
        quantize = False

        if random_init or not torch.cuda.is_available():
            load_dtype = torch.float32

        module = load_argamba(huggingface_id, revision=revision, dtype=load_dtype)

        if random_init:
            reset_backbone_weights(module)

        self.module = module
        # ArGamba shares BiGamba's 12-symbol alphabet with token id = position in it. Verified
        # behaviourally rather than assumed: each homopolymer's next-token argmax is its own base
        # (see tests/test_argamba_config.py), which would not hold under a shifted mapping.
        self.tokenizer = make_gamba_tokenizer()
        self.embedding_dim = int(module.hidden_size)
        self._context_window = int(block.get("context_size", 0))

        import logging

        logging.getLogger(__name__).info(
            "ArGamba loaded: %s task=%s -> embedding_dim=%d",
            huggingface_id, module.training_task, self.embedding_dim
        )

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): max-fill the context window with genomic flank, splitting
        # the total as evenly as possible with the odd bp going right.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        return (total_flank // 2, (total_flank + 1) // 2)

    def hidden_states(
        self, module: Any, input_ids: Tensor, attention_mask: Tensor,
    ) -> Tensor:
        """
        Per-position hidden states `(B, L, hidden_size)` at nucleotide resolution

        The trunk is causal, so position `i` sees only positions `<= i` -- unlike BiGamba, whose
        bidirectional scan lets every position see the whole window. The head still reads the
        oligo's positions, which therefore carry left flank but no right flank context.
        """

        del attention_mask

        out = module(input_ids=input_ids)
        hidden = out["representation"] if isinstance(out, dict) else out.representation

        assert hidden.shape[-1] == self.embedding_dim, (
            f"ArGamba hidden width {tuple(hidden.shape)} last dim != embedding_dim "
            f"{self.embedding_dim} (input_ids {tuple(input_ids.shape)})"
        )

        return hidden
