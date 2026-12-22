"""
Paper models: PhyloGPN (`phylogpn`)

PhyloGPN backbone: a phylogenetic-likelihood CNN (Benegas et al., arXiv:2503.03773)

PhyloGPN is a reverse-complement-equivariant ByteNet CNN that emits rate-matrix parameters
for Felsenstein's F81 model, trained to maximize the likelihood of columns in the Zoonomia
mammalian alignment given a phylogenetic tree. Its signal is cross-species conservation, so
it sits in the supervised arm of the benchmark alongside the other supervised sequence models.

We tap `get_embeddings`, the layer-normed trunk output, and discard the F81 head. The head
matters here more than usual: the module's own `forward` returns a DICT of four per-nucleotide
logit tracks keyed "A"/"C"/"G"/"T", not hidden states, so calling it would yield 4 dimensions
instead of 960.

The trunk is 40 valid-convolution blocks alternating dilation 1 and 5 with centre-trimmed
residuals, giving a receptive field of 481 and a trim of 240 per side -- the same valid-conv
contract as `ChromBPNetBackbone`. Output is already at nucleotide resolution, so no
upsampling bridge is needed.

that loads through the `cnn` family and is currently out of the sweep.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutput

from reporter.models import Backbone, register_backbone, resolve_backbone
def phylogpn_tokenizer(seqs: list[str], *, max_length: int | None = None) -> Tensor:
    """Encode A/C/G/T/N at nucleotide resolution; reserve token 5 for padding."""
    alphabet = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
    length = max_length or max(map(len, seqs))
    encoded = torch.full((len(seqs), length), 5, dtype=torch.long)
    for row, sequence in enumerate(seqs):
        values = [alphabet.get(base.upper(), 4) for base in sequence[:length]]
        encoded[row, : len(values)] = torch.tensor(values, dtype=torch.long)
    return encoded


phylogpn_tokenizer.pad_token_idx = 5

REMOTE_CLASS: str = "modeling_phylogpn.PhyloGPNModel"
PHYLOGPN_HIDDEN_DIM: int = 960
PHYLOGPN_KERNEL_SIZE: int = 5
PHYLOGPN_NUM_STACKS: int = 20
PHYLOGPN_STACK_SIZE: int = 2


def compute_crop_offset(kernel_size: int = PHYLOGPN_KERNEL_SIZE,
        num_stacks: int = PHYLOGPN_NUM_STACKS, stack_size: int = PHYLOGPN_STACK_SIZE) -> int:
    """
    Positions trimmed from each side, i.e. (receptive_field - 1) // 2

    Mirrors the upstream schedule `num_stacks * [kernel_size ** i for i in range(stack_size)]`,
    so the default 20 x [1, 5] gives a receptive field of 481 and a trim of 240.
    """

    dilation_rate_list = num_stacks * [kernel_size ** index for index in range(stack_size)]
    receptive_field = 1 + sum((kernel_size - 1) * rate for rate in dilation_rate_list)

    return (receptive_field - 1) // 2


PHYLOGPN_CROP_OFFSET: int = compute_crop_offset()


def phylogpn_flank_size(oligo_length: int) -> tuple[int, int]:
    """ Valid-conv flank is the receptive-field radius, symmetric and oligo-independent """

    del oligo_length

    return (PHYLOGPN_CROP_OFFSET, PHYLOGPN_CROP_OFFSET)


def load_phylogpn_module(huggingface_id: str, *, revision: str | None = None) -> nn.Module:
    """
    Load the checkpoint's remote module, working around its transformers 4.x lineage

    `AutoModel.from_pretrained(..., trust_remote_code=True)` does NOT work: the checkpoint
    targets transformers 4.57.6, and its `PhyloGPNModel.__init__` never calls `post_init()`,
    which is what populates the tied-weights bookkeeping in transformers 5.x. Loading then
    dies with `AttributeError: 'PhyloGPNModel' object has no attribute
    'all_tied_weights_keys'`.

    The class is resolved first and patched directly rather than patching `PreTrainedModel`
    globally, so no other model can be affected. An empty mapping is correct here: a ByteNet
    CNN ties no weights.
    """

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_class = get_class_from_dynamic_module(REMOTE_CLASS, huggingface_id, revision=revision)

    if not hasattr(model_class, "all_tied_weights_keys"):
        model_class.all_tied_weights_keys = {}

    return model_class.from_pretrained(huggingface_id, revision=revision)


class PhyloGPNConfigShim:
    """
    Minimal HF-compatible config so the trainer and peft can introspect the adapter

    Mirrors `GatedCNNConfig` in `models/cnn.py`: `.hidden_size` for the dim probe and `to_dict()`
    because peft's `BaseTuner.get_model_config` expects a real dict.
    """

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = int(hidden_size)

    def to_dict(self) -> dict[str, Any]:
        return {"hidden_size": self.hidden_size, "model_type": "phylogpn"}


class PhyloGPNAdapter(nn.Module):
    """
    Wraps the remote module so its forward returns an HF-`BaseModelOutput`-like object

    Calls `get_embeddings`, NOT the module's `forward`: the latter is the F81 head and
    returns a dict of four logit tracks rather than hidden states.
    """

    def __init__(self, module: nn.Module, *, model_dim: int) -> None:
        super().__init__()

        self.trunk = module
        self.config = PhyloGPNConfigShim(model_dim)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None,
        output_hidden_states: bool = False, **__: Any,
    ) -> Any:
        del attention_mask, output_hidden_states  # dense CNN: no mask, single hidden state

        return BaseModelOutput(last_hidden_state=self.trunk.get_embeddings(input_ids))


@register_backbone
class PhyloGPN1Backbone(Backbone):
    """
    PhyloGPN's conv trunk as a benchmark backbone

    YAML fields: `huggingface_id`, `revision`. Valid-conv, so `flank_size` returns the
    receptive-field radius per side, matching `ChromBPNetBackbone` and `CNNBackbone`.
    """

    FAMILY = "phylogpn"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        del dtype, quantize  # small fp32 CNN: no autocast fork, no 4-bit path

        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        revision = block.get("revision")
        module = load_phylogpn_module(huggingface_id, revision=revision)

        if random_init:
            from reporter.models import reset_backbone_weights

            reset_backbone_weights(module)

        self.module = PhyloGPNAdapter(module, model_dim=PHYLOGPN_HIDDEN_DIM)
        self.tokenizer = phylogpn_tokenizer
        self.embedding_dim = PHYLOGPN_HIDDEN_DIM
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        self.crop_offset = compute_crop_offset(
            kernel_size=int(getattr(module.config, "kernel_size", PHYLOGPN_KERNEL_SIZE)),
            num_stacks=int(getattr(module.config, "num_stacks", PHYLOGPN_NUM_STACKS)),
            stack_size=int(getattr(module.config, "stack_size", PHYLOGPN_STACK_SIZE)),
        )

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        del oligo_length  # valid-conv flank is the receptive-field radius, symmetric

        return (self.crop_offset, self.crop_offset)
