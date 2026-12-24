"""Dense execution of unchanged routed experts, with no capacity/token dropping."""
import torch
from torch.nn import functional as F


def static_experts(self, hidden_states, top_k_index, top_k_weights):
    assert hidden_states.dtype == torch.float32
    result = torch.zeros_like(hidden_states)
    # Preserve ascending expert accumulation order. Computing unused tokens
    # keeps every matrix shape static; their zero route weight removes them.
    for index in range(self.num_experts):
        gate, up = F.linear(hidden_states, self.gate_up_proj[index]).chunk(2, dim=-1)
        value = F.linear(self.act_fn(gate) * up, self.down_proj[index])
        weight = torch.where(top_k_index == index, top_k_weights, 0.).sum(-1, keepdim=True)
        result = result + value * weight
    return result
