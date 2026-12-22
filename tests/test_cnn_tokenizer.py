"""CNN tokenizers support checkpoints with five or six vocabulary entries."""
import json

import pytest
import torch

from reporter.models.cnn import GatedCNNTokenizer, load_gated_cnn


@pytest.mark.parametrize("size,pad", [(5, 4), (6, 5)])
def test_padding_stays_within_loaded_vocabulary(tmp_path, size, pad):
    (tmp_path / "model.py").write_text('''
from torch import nn
class CNN(nn.Module):
    def __init__(self, num_tokens, reduce_window=True):
        super().__init__()
        self.model_dim = 4
        self.embedding = nn.Embedding(num_tokens, 4)
    def encode(self, ids):
        return self.embedding(ids)
''')
    (tmp_path / "config.json").write_text(json.dumps({"num_tokens": size}))
    model, tokenize = load_gated_cnn(str(tmp_path), random_init=True)
    tokens = tokenize(["ACGTN-?", "A"])
    assert tokens.tolist() == [[0, 1, 2, 3, 4, pad, 4], [0, pad, pad, pad, pad, pad, pad]]
    assert tokenize.pad_token_idx == pad
    assert torch.isfinite(model(tokens).last_hidden_state).all()
    assert GatedCNNTokenizer()(["-"]).item() == 5


def test_unknown_vocabulary_fails():
    with pytest.raises(ValueError, match="Unsupported CNN vocabulary"):
        GatedCNNTokenizer(4)
