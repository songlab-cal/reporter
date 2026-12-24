"""Preserve upstream attention while executing each head as an ordinary mm."""
import math
import torch
from reporter.trainium.jepa_dnabert2.independent_matmul import independent_matmul
from reporter.models.vendored.jepa_dnabert2 import bert_layers as upstream

_original = upstream.BertUnpadSelfAttention.forward


def forward(self, hidden_states, cu_seqlens, max_seqlen_in_batch, indices, attn_mask, bias):
    if hidden_states.device.type != 'neuron':
        return _original(self, hidden_states, cu_seqlens, max_seqlen_in_batch, indices, attn_mask, bias)
    assert self.p_dropout or upstream.flash_attn_qkvpacked_func is None
    qkv = self.Wqkv(hidden_states)
    qkv = upstream.pad_input(qkv, indices, cu_seqlens.shape[0] - 1, max_seqlen_in_batch)
    qkv = upstream.rearrange(qkv, 'b s (t h d) -> b s t h d', t=3, h=self.num_attention_heads)
    q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3)
    k = qkv[:, :, 1, :, :].permute(0, 2, 3, 1)
    v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3)
    scores = independent_matmul(q, k) / math.sqrt(self.attention_head_size)
    scores = scores + bias
    probabilities = torch.nn.functional.softmax(scores, dim=-1)
    probabilities = self.dropout(probabilities)
    attention = independent_matmul(probabilities, v).permute(0, 2, 1, 3)
    attention = upstream.unpad_input_only(attention, torch.squeeze(attn_mask) == 1)
    return upstream.rearrange(attention, 'nnz h d -> nnz (h d)')


def install():
    assert upstream.BertUnpadSelfAttention.forward in (_original, forward)
    upstream.BertUnpadSelfAttention.forward = forward


def uninstall():
    upstream.BertUnpadSelfAttention.forward = _original
