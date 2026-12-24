"""
Evo 2 (StripedHyena) -- Arc Institute's own definition, on CPU and AWS Trainium.

Vendored from `github.com/ArcInstitute/evo2` + `github.com/Zymrael/vortex`
(Apache-2.0) and patched to run in plain PyTorch. See `VENDORED.md` for the
source commits and the full patch list.

    from reporter.trainium.evo2.arc import load

    model = load("evo2-7b", device="neuron", max_blocks=11)   # fp32
    hidden = model(input_ids)                    # (B, L, config.hidden_size)
"""

from reporter.trainium.evo2.arc.config import Evo2ArcConfig
from reporter.trainium.evo2.arc.loading import default_checkpoint_path, load_arc_state_dict, load_into
from reporter.trainium.evo2.arc.model import Evo2ArcForCausalLM, StripedHyena

__all__ = [
    "Evo2ArcConfig",
    "Evo2ArcForCausalLM",
    "StripedHyena",
    "load",
    "load_arc_state_dict",
    "load_into",
    "default_checkpoint_path",
]


def load(
    alias: str = "evo2-1b",
    *,
    device: str = "cpu",
    dtype=None,
    max_blocks: int | None = None,
    checkpoint: str | None = None,
    causal_lm: bool = False,
):
    """Build the ported Evo2 and load Arc's weights.

    Arguments:
        alias: config key (`evo2-1b`, `evo2-7b`).
        max_blocks: build only the first N blocks. The MPRA fine-tune reads out
            at `blocks.10.mlp.l3` for both backbones, so 11 is enough -- half the
            model on 1B (of 25), roughly a third of it on 7B (of 32).
        causal_lm: wrap in the tied LM head (only the training-parity notebook
            needs logits; the fine-tune path does not).

    Weights are Arc's own (`arcinstitute/<model>`), never a third-party
    re-upload. fp32 by default -- bf16 collapses some Evo2 activations to zero
    on Neuron.
    """
    import torch

    dtype = torch.float32 if dtype is None else dtype

    config = Evo2ArcConfig.for_alias(alias)
    path = checkpoint or default_checkpoint_path(config.get("huggingface_id", "evo2_1b_base"))

    if causal_lm:
        model = Evo2ArcForCausalLM(config, max_blocks=max_blocks)
        target = model.backbone
    else:
        model = StripedHyena(config, max_blocks=max_blocks)
        target = model

    load_into(
        target, path, dtype=dtype, max_blocks=max_blocks,
        column_split=config.get("column_split", True),
    )

    return model.to(dtype).to(torch.device(device))
