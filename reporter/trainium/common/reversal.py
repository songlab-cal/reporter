"""Exact native reversal using contiguous row gathers; scoped to this worker."""
from contextlib import contextmanager
import torch

_kernel=None
_indices={}

def _reverse_axis(x,axis):
    global _kernel
    if _kernel is None:
        from torch_neuronx import wrap_nki
        from nkilib.experimental.misc.gather import gather
        _kernel=wrap_nki(gather)
    axis=axis%x.ndim
    order=[axis]+[i for i in range(x.ndim) if i!=axis]
    inverse=[order.index(i) for i in range(x.ndim)]
    y=x.permute(order).contiguous();shape=y.shape
    key=(shape[0],str(x.device))
    if key not in _indices:
        _indices[key]=torch.arange(shape[0]-1,-1,-1,dtype=torch.int32).to(x.device)
    y=_kernel(y.reshape(shape[0],-1),0,_indices[key])
    return y.reshape(shape).permute(inverse).contiguous()

class _Flip(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dims):
        ctx.dims=dims
        for dim in dims:x=_reverse_axis(x,dim)
        return x
    @staticmethod
    def backward(ctx,gradient):
        for dim in reversed(ctx.dims):gradient=_reverse_axis(gradient,dim)
        return gradient,None

@contextmanager
def native_reversals():
    original_torch=torch.flip;original_tensor=torch.Tensor.flip
    def flip(input,*args,dims=None):
        # Accept every spelling torch does: flip(1), flip(1,2), flip((1,2)), flip(dims=(1,2))
        if dims is None:dims=args[0] if len(args)==1 and isinstance(args[0],(tuple,list)) else args
        dims=(dims,) if isinstance(dims,int) else tuple(dims)
        if input.device.type!='neuron':return original_torch(input,dims)
        normalized=tuple(d%input.ndim for d in dims)
        if len(set(normalized))!=len(normalized):raise ValueError('Repeated reversal dimensions')
        # The qualified PlantCAD and Gamba shapes have even dimensions. Retain ordinary
        # behavior for unrelated tensors outside the row-gather kernel contract.
        if not input.numel() or any(input.shape[d]%2 for d in normalized):
            return original_torch(input,dims)
        return _Flip.apply(input,normalized)
    torch.flip=flip;torch.Tensor.flip=flip
    try:yield
    finally:torch.flip=original_torch;torch.Tensor.flip=original_tensor
