"""Differentiable linear recurrence for the pinned float32 Mamba-1 models.

The native operator is the same pinned NKI linear_scan already used by the
qualified Evo2 adapter. Unlike its fixed-modal use, Mamba needs gradients for
both the per-position decay and input; both are explicitly returned here.
"""
from functools import lru_cache
from typing import List
import torch
from torch import Tensor


@torch.jit.script
def reference_scan(decay: Tensor, data: Tensor) -> Tensor:
    state = torch.zeros_like(data[:, 0])
    decay_time = decay.transpose(0, 1).contiguous()
    data_time = data.transpose(0, 1).contiguous()
    values = torch.jit.annotate(List[Tensor], [])
    for i in range(data.size(1)):
        state = decay_time[i] * state + data_time[i]
        values.append(state)
    return torch.stack(values, dim=0).transpose(0, 1).contiguous()


@lru_cache(maxsize=1)
def native_scan():
    from torch_neuronx import wrap_nki
    from nkilib.experimental.scan.linear_scan import linear_scan
    return wrap_nki(linear_scan)


def scan_forward(decay, data):
    if decay.device.type == "neuron":
        return native_scan()(decay.contiguous(), data.contiguous())[0]
    return reference_scan(decay, data)


@lru_cache(maxsize=1)
def native_reverse():
    from torch_neuronx import wrap_nki
    from reporter.trainium.gamba.reverse_nki import reverse_rows
    return wrap_nki(reverse_rows)


def reverse_free(value):
    if value.device.type == "neuron" and value.ndim == 2 and value.shape[1] == 2048 and value.shape[0] % 128 == 0:
        return native_reverse()(value.contiguous())
    return value.flip(-1)


class LinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay, data):
        states = scan_forward(decay, data)
        ctx.save_for_backward(decay, states)
        return states

    @staticmethod
    def backward(ctx, gradient):
        decay, states = ctx.saved_tensors
        # g[t] = dy[t] + decay[t+1] * g[t+1]. The final decay is irrelevant
        # because the reversed recurrence starts with zero accumulated state.
        shifted = torch.cat([decay[:, 1:], torch.zeros_like(decay[:, :1])], dim=1)
        adjoint = reverse_free(scan_forward(reverse_free(shifted), reverse_free(gradient)))
        previous = torch.cat([torch.zeros_like(states[:, :1]), states[:, :-1]], dim=1)
        return adjoint * previous, adjoint


def selective_scan(x, dt, A, B, C, D=None, z=None):
    if any(t.dtype != torch.float32 for t in (x, dt, A, B, C)):
        raise ValueError("This first Mamba qualification preserves the float32 recipe")
    batch, channels, length = x.shape
    states = A.shape[1]
    assert B.shape == C.shape == (batch, states, length)
    decay = torch.exp(dt[:, :, None, :] * A[None, :, :, None])
    data = (dt * x)[:, :, None, :] * B[:, None, :, :]
    hidden = LinearRecurrence.apply(decay.reshape(-1, length), data.reshape(-1, length))
    output = (hidden.reshape(batch, channels, states, length) * C[:, None, :, :]).sum(2)
    if D is not None:
        output = output + x * D[None, :, None]
    if z is not None:
        output = output * torch.nn.functional.silu(z)
    return output


def jamba_slow_forward(self, input_states, cache_params=None, attention_mask=None):
    if cache_params is not None:
        raise ValueError("This qualification is restricted to full-sequence feature extraction")
    length = input_states.shape[1]
    projected = self.in_proj(input_states).transpose(1, 2)
    hidden, gate = projected.chunk(2, dim=1)
    if attention_mask is not None:
        hidden = hidden * attention_mask.unsqueeze(1)
    hidden = self.act(self.conv1d(hidden)[..., :length])
    if attention_mask is not None:
        hidden = hidden * attention_mask.unsqueeze(1)
    parameters = self.x_proj(hidden.transpose(1, 2))
    dt, B, C = torch.split(parameters, [self.time_step_rank, self.ssm_state_size, self.ssm_state_size], dim=-1)
    dt, B, C = self.dt_layernorm(dt), self.b_layernorm(B), self.c_layernorm(C)
    dt = torch.nn.functional.softplus(self.dt_proj(dt)).transpose(1, 2)
    output = selective_scan(hidden, dt, -torch.exp(self.A_log.float()),
                            B.transpose(1, 2), C.transpose(1, 2), self.D, gate)
    return self.out_proj(output.transpose(1, 2))
