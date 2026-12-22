"""
Trainer-compatible collator that turns dataset rows into `forward` kwargs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor

from reporter.data import (
    CENTRAL_LENGTH_COL,
    CENTRAL_START_COL,
    SEQ_COL,
    SUBSET_COL,
    StudySchema,
)


def make_collator(
    tokenizer: Any,
    schema: StudySchema,
    *,
    pad_to_multiple_of: int = 128,
    max_length: int = 512,
    tokens_to_nucleotides: Callable[[int], int] | None = None,
    crop_offset: int = 0,
):
    """Build a Trainer-compatible collator that returns the model's `forward` kwargs.

    `pad_to_multiple_of` is applied in token space and is backbone-specific:
    NTv3's U-Net needs multiples of 128 (it downsamples 7x); CNN / Baseline
    backbones use 1 (no constraint). The dataset already spliced any reference
    flanks onto `seq` and reports the tested oligo's span as `central_start` /
    `central_length`; the collator turns that span into `central_mask` so the head
    pools only over the original-oligo nucleotide positions.

    `central_mask` is built at NUCLEOTIDE resolution -- the head is uniform across
    backbones and pools per nucleotide, so a k-mer backbone must upsample its
    hidden states to nucleotide resolution (`Backbone.hidden_states`). The mask's
    length is `backbone.tokens_to_nucleotides(token_length) - 2 * crop_offset`;
    the default is identity (1 nucleotide per token, correct for NTv3/CNN/baseline).
    """

    pad_id = getattr(tokenizer, "pad_token_idx", None) or 0
    input_cols = schema.input_columns
    output_cols = schema.output_columns
    bin_cols = schema.bins
    to_nucleotides = tokens_to_nucleotides if tokens_to_nucleotides is not None else (
        lambda token_length: token_length
    )

    def collate(batch: list[dict[str, Any]]) -> dict[str, Tensor]:
        central_ranges: list[tuple[int, int]] = []
        seq_list: list[str] = []

        for item in batch:
            seq = str(item[SEQ_COL])
            central_start = int(item.get(CENTRAL_START_COL, 0))
            central_length = int(item.get(CENTRAL_LENGTH_COL, len(seq)))
            central_ranges.append((central_start, central_start + central_length))
            seq_list.append(seq)

        input_ids = tokenizer(seq_list, max_length=max_length)

        # Pad the time axis up to a multiple of `pad_to_multiple_of` so the
        # NTv3 U-Net's repeated halving lands on integer lengths.
        seq_length = input_ids.shape[1]
        num_remaining = seq_length % pad_to_multiple_of

        if num_remaining != 0:
            extra = pad_to_multiple_of - num_remaining
            pad_block = input_ids.new_full((input_ids.shape[0], extra), pad_id)
            input_ids = torch.concat([input_ids, pad_block], dim=1)

        # Attention mask comes from `input_ids != pad_token_idx` -- the minimal
        # tokenizer protocol only emits `input_ids`, so the collator owns the
        # mask construction.
        attention_mask = (input_ids != pad_id).to(torch.long)

        # central_mask: 1 only at the original-oligo nucleotide positions, 0 at
        # flank and pad. Built at nucleotide resolution in the model's OUTPUT
        # coordinates: valid-conv backbones (CNN with reduce_window) trim
        # `crop_offset` positions per side, so the output is `2 * crop_offset`
        # shorter and a nucleotide n maps to output position n - crop_offset.
        # Same-length backbones use crop_offset = 0 (identity). A k-mer backbone's
        # `tokens_to_nucleotides` gives the upsampled nucleotide length so the
        # mask and its (upsampled) hidden states share a length. Clamp defensively.
        output_length = max(to_nucleotides(input_ids.shape[1]) - 2 * crop_offset, 0)
        central_mask = input_ids.new_zeros((input_ids.shape[0], output_length), dtype=torch.long)

        for i, (nucleotide_start_idx, nucleotide_stop_idx) in enumerate(central_ranges):
            clamped_start = min(max(nucleotide_start_idx - crop_offset, 0), output_length)
            clamped_stop  = min(max(nucleotide_stop_idx - crop_offset, 0), output_length)

            if clamped_stop > clamped_start:
                central_mask[i, clamped_start:clamped_stop] = 1

        if schema.kind == "binned":
            data_tensors = {
                "bin_counts": torch.tensor(
                    np.stack([[float(item[col]) for col in bin_cols] for item in batch], axis=0),
                    dtype=torch.float32,
                ),
            }
        else:
            data_tensors = {
                "input_count": torch.tensor(
                    np.stack([[float(item[col]) for col in input_cols] for item in batch], axis=0),
                    dtype=torch.float32,
                ),
                "output_count": torch.tensor(
                    np.stack([[float(item[col]) for col in output_cols] for item in batch], axis=0),
                    dtype=torch.float32,
                ),
            }

        weights = torch.tensor([float(item["weight"]) for item in batch], dtype=torch.float32)

        # 63-bit stable hash for grouping rows by subset within an eval pass
        # -- collision-free for any realistic dataset. blake2b avoids the
        # PYTHONHASHSEED randomisation of Python's built-in `hash()`.
        import hashlib

        subset_ids = torch.tensor(
            [
                int.from_bytes(
                    hashlib.blake2b(str(item.get(SUBSET_COL, "")).encode(), digest_size=8).digest(),
                    "big",
                )
                & 0x7FFFFFFFFFFFFFFF
                for item in batch
            ],
            dtype=torch.int64,
        )

        collated = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "central_mask": central_mask,
            "weights": weights,
            "subset_ids": subset_ids,
            **data_tensors,
        }

        # Allele-pair studies (variant_metric "variant", surfaced as variant_corr): group
        # rows into alleles within a subset by hashing the (flanked) seq, so replicate
        # rows of one allele collapse together and ref/alt separate. Only emitted where used.
        if schema.variant_metric == "variant":
            collated["allele_ids"] = torch.tensor(
                [
                    int.from_bytes(
                        hashlib.blake2b(seq.encode(), digest_size=8).digest(), "big",
                    )
                    & 0x7FFFFFFFFFFFFFFF
                    for seq in seq_list
                ],
                dtype=torch.int64,
            )

        return collated

    return collate
