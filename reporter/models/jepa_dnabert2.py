"""
Paper models: JEPA-DNABERT2 (`jepa_dnabert2`)

Strict released JEPA-DNABERT2 encoder with the pinned upstream torch path.
"""
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoTokenizer

from reporter.models import Backbone, register_backbone, resolve_backbone, reset_backbone_weights
from reporter.models.dnabert2 import DNABERT2Backbone, load_encoder_state


def read_target(block):
    overlay = block["state_dict_override"]
    path = hf_hub_download(overlay["repo"], overlay["file"], revision=overlay["revision"])
    value = torch.load(path, map_location="cpu", weights_only=True)
    return value["model_state_dict"] if "model_state_dict" in value else value


@register_backbone
class JEPADNABERT2Backbone(DNABERT2Backbone):
    FAMILY = "jepa_dnabert2"

    def __init__(self, alias, *, dtype=torch.float32, quantize=False, random_init=False):
        if quantize:
            raise ValueError("JEPA-DNABERT2 uses unquantized LoRA")
        # Vendor the two pinned Python encoder files verbatim. Omitting its
        # optional CUDA/Triton module selects upstream's existing torch path,
        # without the HF dependency scanner insisting on a CUDA-only package.
        from reporter.models.vendored.jepa_dnabert2.bert_layers import BertModel
        from reporter.models.dnabert2 import DNABERT2Tokenizer
        block = resolve_backbone(alias)
        source, revision = block["huggingface_id"], block["revision"]
        config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=True)
        self.tokenizer = DNABERT2Tokenizer(AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=True))
        config.pad_token_id = self.tokenizer.pad_token_idx
        with torch.device("cpu"):
            self.module = BertModel(config, add_pooling_layer=False)
        load_encoder_state(self.module, read_target(block))
        self.embedding_dim = config.hidden_size
        self._context_window = block["context_size"]
        self.pad_to_multiple_of = 1
        self.crop_offset = 0
        if random_init:
            reset_backbone_weights(self.module)


