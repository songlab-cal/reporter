"""
Paper models: AlphaGenome (`alphagenome`)

AlphaGenome backbone: the convolutional encoder alone, transformer tower discarded

AlphaGenome (Avsec et al. 2026) reads up to 1 Mb through a U-Net encoder, a transformer
tower and per-assay decoders. None of that long-range machinery has anything to integrate
over an oligo assayed in isolation, which is why the manuscript originally excluded the
family. Murphy et al. (Genomics x AI, 2026-02-20) showed the useful part survives the
amputation: keep the ~90M-parameter convolutional encoder, drop the tower and every
decoder head, and a regression head on the raw encoder output reaches state of the art on
lentiMPRA. What enters the benchmark is therefore that trunk, not the published model --
the same relationship other task-specific wrappers have to their trunks.

The trunk pools 128x, so `hidden_states` upsamples with `repeat_interleave(128)`,
following `SeiBackbone` and `CarbonBackbone`: an encoder position jointly encodes its
128 bp with no recoverable sub-position structure, making nearest-neighbour the honest
reconstruction. This is a far coarser upsample than Sei's 16x -- a 200 bp oligo spans
barely two encoder positions -- and that coarseness is a real property of the model, not
an artifact of the wrapper.

Weights are `gtca/alphagenome_pytorch`, converted from the official JAX checkpoint and
subject to Google DeepMind's AlphaGenome Model Terms (non-commercial research only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutput

from reporter.models import Backbone, register_backbone, resolve_backbone

_ALPHABET: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4, "-": 5}
_UNKNOWN_TOKEN_IDX: int = _ALPHABET["N"]
_PAD_TOKEN_IDX: int = _ALPHABET["-"]

ENCODER_RESOLUTION_BP: int = 128
ENCODER_DIM: int = 1536
ENCODER_PREFIX: str = "encoder."
# Width of the encoder's pre-pooling embedding, `intermediates["bin_size_1"]`, read off
# `encoder.dna_embedder.block.conv.weight` in the released checkpoint.
BASE_RESOLUTION_DIM: int = 768
# The key `SequenceEncoder.forward` files its base-resolution skip under.
BASE_RESOLUTION_KEY: str = "bin_size_1"
READOUT_CHOICE_TUPLE: tuple[str, ...] = ("trunk", "trunk+base")


def alphagenome_tokenizer(seqs: list[str], *, max_length: int | None = None) -> Tensor:
    """
    1-bp tokenizer over `ACGTN-` (pad id 5); unknown characters map to N (id 4)

    Returns a `(B, L)` LongTensor right-padded to the longest sequence, matching
    the shared nucleotide tokenizer. N and pad both become all-zero one-hot columns downstream, which
    is how AlphaGenome's own preprocessing represents an unknown base.
    """

    encoded_seqs = [
        [_ALPHABET.get(char, _UNKNOWN_TOKEN_IDX) for char in seq.upper()] for seq in seqs
    ]

    if max_length is not None:
        encoded_seqs = [id_list[:max_length] for id_list in encoded_seqs]

    width = max((len(id_list) for id_list in encoded_seqs), default=0)

    for id_list in encoded_seqs:
        id_list.extend([_PAD_TOKEN_IDX] * (width - len(id_list)))

    return torch.tensor(encoded_seqs, dtype=torch.long)


alphagenome_tokenizer.pad_token_idx = _PAD_TOKEN_IDX


def ids_to_one_hot_nlc(input_ids: Tensor) -> Tensor:
    """
    `(B, L)` token ids -> `(B, L, 4)` float one-hot; N and pad become all-zeros

    Channels-last, matching `SequenceEncoder.forward`
    takes NLC and transposes internally.
    """

    one_hot = nn.functional.one_hot(input_ids, num_classes=len(_ALPHABET))[..., :4]

    return one_hot.to(torch.float32)


class AlphaGenomeConfig:
    """
    Minimal HF-compatible config so the trainer and peft can introspect the adapter

    Records the trunk dimensions required to reconstruct the checkpoint.
    """

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = int(hidden_size)

    def to_dict(self) -> dict[str, Any]:
        return {"hidden_size": self.hidden_size, "model_type": "alphagenome"}


class AlphaGenomeAdapter(nn.Module):
    """
    Wraps `SequenceEncoder` so its forward returns an HF-`BaseModelOutput`-like object

    The encoder returns `(trunk, intermediates)` with the trunk in NCL at 128 bp resolution.

    Under `readout="trunk"` we keep only the trunk, transposed to `(B, L // 128, 1536)`, and the
    backbone upsamples it 128x. That is deep but coarse: the encoder pools 128 bp per position, so
    every oligo in the panel -- at most 249 bp -- falls inside two or three trunk positions, and the
    upsampled block carries that many distinct vectors tiled across the element.

    Under `readout="trunk+base"` we additionally surface `intermediates["bin_size_1"]`, the 768-wide
    pre-pooling embedding, which is at TRUE base resolution. The two are complementary rather than
    redundant: the trunk is deep and coarse, the skip is shallow (a 15-wide convolution plus one
    residual block) and fine. The backbone concatenates them to 2304 channels after upsampling the
    trunk. This costs no new parameters, since both tensors are already computed in the same forward
    pass, and it does not touch the released decoder, whose 126 tensors we do not load and which was
    trained to consume transformer-tower output rather than raw encoder output.
    """

    def __init__(self, encoder: nn.Module, *, model_dim: int, readout: str = "trunk") -> None:
        super().__init__()

        assert readout in READOUT_CHOICE_TUPLE, f"unknown readout {readout!r}"

        self.encoder = encoder
        self.readout = readout
        self.config = AlphaGenomeConfig(model_dim)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        output_hidden_states: bool = False,
        **__: Any,
    ) -> Any:
        del attention_mask, output_hidden_states  # dense CNN: no mask, single hidden state

        trunk, intermediate_dict = self.encoder(ids_to_one_hot_nlc(input_ids))
        hidden = trunk.swapaxes(1, 2)

        if self.readout == "trunk":
            return BaseModelOutput(last_hidden_state=hidden)

        base_hidden = intermediate_dict[BASE_RESOLUTION_KEY].swapaxes(1, 2)

        assert base_hidden.shape[1] == input_ids.shape[1], (
            f"{BASE_RESOLUTION_KEY} is {base_hidden.shape[1]} positions for {input_ids.shape[1]} "
            f"input bases; it is meant to be the pre-pooling, base-resolution skip"
        )

        # Two tensors at different resolutions, so they are returned separately and the backbone
        # upsamples the trunk before concatenating. Packing them here would hide the resolution gap.
        return BaseModelOutput(last_hidden_state=hidden, hidden_states=(base_hidden,))


def load_alphagenome_encoder(checkpoint_path: Path | None) -> nn.Module:
    """
    Build a `SequenceEncoder` and load the encoder slice of a full AlphaGenome checkpoint

    The released safetensors holds all 677 tensors of the full model; only the 80 under
    `encoder.` are wanted, so we strip the prefix and load those. Strict, because a
    silently half-initialized trunk would read as a merely weak backbone rather than as
    a loading bug, and the benchmark would report the wrong thing about the model.
    """

    from alphagenome_pytorch.model import SequenceEncoder

    encoder = SequenceEncoder()

    if checkpoint_path is None:
        return encoder

    assert checkpoint_path.exists(), f"missing AlphaGenome checkpoint {checkpoint_path}"

    full_state_dict = load_file(str(checkpoint_path), device="cpu")
    encoder_state_dict = {
        key.removeprefix(ENCODER_PREFIX): tensor
        for key, tensor in full_state_dict.items()
        if key.startswith(ENCODER_PREFIX)
    }

    encoder.load_state_dict(encoder_state_dict, strict=True)

    return encoder


@register_backbone
class AlphaGenomeBackbone(Backbone):
    """
    AlphaGenome's conv encoder as a benchmark backbone, upsampled to nucleotide resolution

    YAML fields: `checkpoint_path` (full-model safetensors). The encoder's six pooling
    stages plus the embedder pool require `pad_to_multiple_of = 128`; every convolution is
    same-padded, so `crop_offset` stays 0.

    `flank_size` max-fills `context_size` with genomic flank, the same contract every
    other same-length backbone in the panel follows.
    """

    FAMILY = "alphagenome"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        del dtype, quantize  # fp32 CNN trunk: no autocast fork, no 4-bit path

        block = resolve_backbone(alias)
        checkpoint_path = None if random_init else Path(block["checkpoint_path"])

        # `trunk` is the historical behaviour and stays the default, so every committed
        # `alphagenome` row is reproducible. `trunk+base` is opt-in per alias.
        self.readout = str(block.get("readout", "trunk"))

        assert self.readout in READOUT_CHOICE_TUPLE, (
            f"{alias}: readout must be one of {READOUT_CHOICE_TUPLE}, got {self.readout!r}"
        )

        self.module = AlphaGenomeAdapter(
            load_alphagenome_encoder(checkpoint_path), model_dim=ENCODER_DIM, readout=self.readout
        )
        self.tokenizer = alphagenome_tokenizer
        self.embedding_dim = (
            ENCODER_DIM if self.readout == "trunk" else ENCODER_DIM + BASE_RESOLUTION_DIM
        )
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", ENCODER_RESOLUTION_BP))
        self.crop_offset = 0
        self._context_window = int(block.get("context_size", 0))

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        # Same-length model (no crop): fill the context window with genomic flank, the
        # NTv3/Caduceus pattern. `context_size` is already a multiple of
        # `pad_to_multiple_of`, so the filled input needs no padding. The extra bp of an
        # odd total goes right.
        total_flank = self._context_window - oligo_length

        if total_flank <= 0:
            return (0, 0)

        return (total_flank // 2, (total_flank + 1) // 2)

    def tokens_to_nucleotides(self, token_length: int) -> int:
        """
        The trunk emits `token_length // 128` positions, upsampled back to `token_length`

        The head pools at nucleotide resolution and is uniform across backbones, so
        `hidden_states` restores the full length and this reports it for the collator's
        `central_mask`.
        """

        return token_length

    def hidden_states(
        self,
        module: nn.Module,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        """
        Return NUCLEOTIDE-resolution hidden states `(B, L, D)` for the shared head

        Repeat each trunk position 128x rather than interpolating, for the reason given
        in the module docstring. `pad_to_multiple_of` guarantees the input length is a
        multiple of 128, so the upsampled length matches the input exactly.
        """

        del attention_mask  # dense CNN: no mask

        output = module(input_ids=input_ids)
        upsampled = output.last_hidden_state.repeat_interleave(ENCODER_RESOLUTION_BP, dim=1)

        if getattr(module, "readout", "trunk") == "trunk":
            return upsampled

        # The base-resolution skip needs no upsampling; concatenating on the channel axis gives the
        # head a deep-but-coarse half and a shallow-but-per-base half at one length.
        base_hidden = output.hidden_states[0]

        assert base_hidden.shape[1] == upsampled.shape[1], (
            f"base skip is {base_hidden.shape[1]} positions, upsampled trunk is "
            f"{upsampled.shape[1]}; they must share the nucleotide grid before concatenation"
        )

        return torch.concat([upsampled, base_hidden.to(upsampled.dtype)], dim=-1)
