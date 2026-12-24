"""
DNABERT-2 on the encoder files vendored for JEPA-DNABERT2

The CUDA backbone loads DNABERT-2's remote code, which Transformers refuses to import
without the `triton` package. JEPA-DNABERT2 already vendors the same pinned encoder
files and selects their PyTorch attention path. This backbone builds that encoder and
loads the base DNABERT-2 weights into it, so both models share one Neuron adapter.
"""

from __future__ import annotations

import torch

from reporter.models import reset_backbone_weights, resolve_backbone
from reporter.models.dnabert2 import DNABERT2Backbone, DNABERT2Tokenizer, load_encoder_state


class NativeDNABERT2(DNABERT2Backbone):
    """ DNABERT-2 with the vendored encoder in place of the remote code """

    def __init__(self, alias: str, *, dtype: torch.dtype = torch.float32, quantize: bool = False,
            random_init: bool = False) -> None:

        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoTokenizer

        from reporter.models.vendored.jepa_dnabert2.bert_layers import BertModel

        del dtype  # float32 weights; the training loop controls autocast

        if quantize:
            raise ValueError("DNABERT-2 uses unquantized LoRA")

        block = resolve_backbone(alias)
        source, revision = block["huggingface_id"], block["revision"]
        config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=True)
        self.tokenizer = DNABERT2Tokenizer(AutoTokenizer.from_pretrained(source, revision=revision,
            trust_remote_code=True))
        config.pad_token_id = self.tokenizer.pad_token_idx

        # The upstream ALiBi constructor cannot run on a meta device
        with torch.device("cpu"):
            self.module = BertModel(config, add_pooling_layer=False)

        state = torch.load(hf_hub_download(source, "pytorch_model.bin", revision=revision), map_location="cpu",
            weights_only=True)
        load_encoder_state(self.module, state)

        if random_init:
            reset_backbone_weights(self.module)

        self.embedding_dim = int(config.hidden_size)
        self._context_window = int(block["context_size"])
        self.pad_to_multiple_of = 1
        self.crop_offset = 0
