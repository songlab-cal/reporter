"""Candidate device-independent PlantCAD2 operations; not yet device-qualified.

SSD follows state-spaces/mamba's modules/ssd_minimal.py (Tri Dao, Albert Gu,
2024). The outer Mamba2 API and parameter names follow modules/mamba2.py.
Only the exact currently pinned PlantCAD2 configuration is accepted.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def segment_sum(x):
    length=x.shape[-1]
    row=torch.arange(length,device=x.device)
    strict=row[:,None]>row[None,:]
    lower=row[:,None]>=row[None,:]
    expanded=x.unsqueeze(-1).expand(*x.shape,length)
    sums=torch.cumsum(torch.where(strict,expanded,0.),dim=-2)
    return torch.where(lower,sums,-torch.inf)


def ssd(x,dt,A,B,C,D,chunk_size):
    # Keep scan accumulation in FP32 inside the outer BF16 model autocast.
    with torch.autocast(device_type=x.device.type,enabled=False):
        return _ssd(x,dt,A,B,C,D,chunk_size)


def _ssd(x,dt,A,B,C,D,chunk_size):
    """Continuous-to-discrete Mamba2 scan, with FP32 state accumulation."""
    dtype=x.dtype;b,l,h,p=x.shape;n=B.shape[-1]
    assert B.shape[-2]==C.shape[-2]==1,'Only pinned ngroups=1 is supported'
    size=min(chunk_size,l)
    assert l%size==0,'Diagnostic caller must use a chunk-divisible sequence length'
    chunks=l//size
    xx=(x.float()*dt[...,None]).reshape(b,chunks,size,h,p)
    aa=(dt*A).reshape(b,chunks,size,h).permute(0,3,1,2)
    bb=B.float().reshape(b,chunks,size,n)
    cc=C.float().reshape(b,chunks,size,n)
    cumulative=aa.cumsum(-1)
    decay=segment_sum(aa).exp().permute(0,2,1,3,4)
    # Explicit contractions avoid a large B*C*L*L*H*N einsum intermediate.
    cb=torch.matmul(cc,bb.transpose(-1,-2))
    xx_heads=xx.permute(0,1,3,2,4)
    diagonal=torch.matmul(decay*cb[:,:,None,:,:],xx_heads).permute(0,1,3,2,4)
    decay_states=(cumulative[...,-1:]-cumulative).exp().permute(0,2,1,3)
    weighted_b=bb[:,:,None,:,:]*decay_states[...,None]
    states=torch.matmul(weighted_b.transpose(-1,-2),xx_heads).transpose(-1,-2)
    states=torch.cat([torch.zeros_like(states[:,:1]),states],dim=1)
    boundary_decay=segment_sum(F.pad(cumulative[...,-1],(1,0))).exp()
    flat=states.permute(0,2,1,3,4).flatten(-2)
    states=torch.matmul(boundary_decay,flat)[:,:,:-1].reshape(b,h,chunks,p,n).permute(0,2,1,3,4)
    offdiag=torch.matmul(cc[:,:,None,:,:],states.transpose(-1,-2))
    offdiag=(offdiag*cumulative.exp().permute(0,2,1,3)[...,None]).permute(0,1,3,2,4)
    y=(diagonal+offdiag).reshape(b,l,h,p)+x.float()*D.float().reshape(1,1,h,1)
    return y.to(dtype)


def add_norm(x,weight,bias=None,*,residual=None,eps=1e-5,prenorm=False,
             residual_in_fp32=False,is_rms_norm=False,**kwargs):
    if kwargs:raise ValueError(f'Unsupported normalization arguments: {sorted(kwargs)}')
    dtype=x.dtype
    summed=x.float() if residual is None else x.float()+residual.float()
    residual_dtype=residual.dtype if residual is not None else (torch.float32 if residual_in_fp32 else dtype)
    residual_out=summed.to(residual_dtype)
    if is_rms_norm:
        output=summed*torch.rsqrt(summed.square().mean(-1,keepdim=True)+eps)
    else:
        centered=summed-summed.mean(-1,keepdim=True)
        output=centered*torch.rsqrt(centered.square().mean(-1,keepdim=True)+eps)
    output=output*weight.float()
    if bias is not None:output=output+bias.float()
    output=output.to(dtype)
    return (output,residual_out) if prenorm else output


def rms_norm_fn(x,weight,bias=None,**kwargs):
    return add_norm(x,weight,bias,is_rms_norm=True,**kwargs)


class RMSNorm(nn.Module):
    def __init__(self,dim,eps=1e-5,device=None,dtype=None):
        super().__init__();self.eps=eps
        self.weight=nn.Parameter(torch.ones(dim,device=device,dtype=dtype))
        self.register_parameter('bias',None)
    def forward(self,x,residual=None,prenorm=False,residual_in_fp32=False):
        return rms_norm_fn(x,self.weight,residual=residual,eps=self.eps,prenorm=prenorm,residual_in_fp32=residual_in_fp32)


class RMSNormGated(nn.Module):
    def __init__(self,dim,eps=1e-5,device=None,dtype=None):
        super().__init__();self.eps=eps;self.weight=nn.Parameter(torch.ones(dim,device=device,dtype=dtype))
    def forward(self,y,z):
        gated=y.float()*F.silu(z.float())
        return (gated*torch.rsqrt(gated.square().mean(-1,keepdim=True)+self.eps)*self.weight.float()).to(y.dtype)


class Mamba2(nn.Module):
    def __init__(self,d_model,d_state=128,d_conv=4,conv_init=None,expand=2,headdim=64,
                 d_ssm=None,ngroups=1,A_init_range=(1,16),D_has_hdim=False,rmsnorm=True,
                 norm_before_gate=False,dt_min=.001,dt_max=.1,dt_init_floor=1e-4,
                 dt_limit=(0.,float('inf')),bias=False,conv_bias=True,chunk_size=256,
                 use_mem_eff_path=True,layer_idx=None,process_group=None,
                 sequence_parallel=True,device=None,dtype=None):
        super().__init__()
        if (d_ssm is not None or ngroups!=1 or D_has_hdim or not rmsnorm or norm_before_gate
            or process_group is not None or dt_limit!=(0.,float('inf')) or d_conv!=4
            or conv_init is not None or expand!=2 or headdim!=64 or bias or not conv_bias):
            raise ValueError('Only the pinned PlantCAD2 Mamba2 configuration is supported')
        self.d_model=d_model;self.d_state=d_state;self.d_conv=d_conv;self.d_inner=d_model*expand
        self.d_ssm=self.d_inner;self.headdim=headdim;self.ngroups=ngroups;self.nheads=self.d_ssm//headdim
        self.chunk_size=chunk_size;self.layer_idx=layer_idx;self.use_mem_eff_path=False
        kw={'device':device,'dtype':dtype}
        self.in_proj=nn.Linear(d_model,2*self.d_inner+2*d_state+self.nheads,bias=False,**kw)
        channels=self.d_ssm+2*d_state
        self.conv1d=nn.Conv1d(channels,channels,kernel_size=d_conv,groups=channels,padding=d_conv-1,bias=True,**kw)
        dt=torch.exp(torch.rand(self.nheads,**kw)*(math.log(dt_max)-math.log(dt_min))+math.log(dt_min)).clamp_min(dt_init_floor)
        self.dt_bias=nn.Parameter(dt+torch.log(-torch.expm1(-dt)));self.dt_bias._no_weight_decay=True
        alog=torch.empty(self.nheads,device=device,dtype=torch.float32).uniform_(*A_init_range).log().to(dtype=dtype)
        self.A_log=nn.Parameter(alog);self.A_log._no_weight_decay=True
        self.D=nn.Parameter(torch.ones(self.nheads,device=device));self.D._no_weight_decay=True
        self.norm=RMSNormGated(self.d_ssm,eps=1e-5,**kw)
        self.out_proj=nn.Linear(self.d_inner,d_model,bias=False,**kw)
    def forward(self,u,seqlen=None,seq_idx=None,cu_seqlens=None,inference_params=None):
        if any(v is not None for v in [seqlen,seq_idx,cu_seqlens,inference_params]):
            raise ValueError('Only full, unsegmented PlantCAD2 sequences are supported')
        b,l,_=u.shape
        projected=self.in_proj(u)
        z,xbc,dt=torch.split(projected,[self.d_ssm,self.d_ssm+2*self.d_state,self.nheads],dim=-1)
        # causal_conv1d accumulates and applies SiLU in FP32 before the BF16 store.
        padded=F.pad(xbc.float(),(0,0,3,0));weight=self.conv1d.weight[:,0,:].float()
        conv=sum(padded[:,k:k+l,:]*weight[:,k] for k in range(4))+self.conv1d.bias.float()
        xbc=F.silu(conv).to(projected.dtype)
        x,B,C=torch.split(xbc,[self.d_ssm,self.d_state,self.d_state],dim=-1)
        delta=F.softplus(dt.float()+self.dt_bias.float())
        y=ssd(x.reshape(b,l,self.nheads,self.headdim),delta,-self.A_log.float().exp(),
              B.reshape(b,l,1,self.d_state),C.reshape(b,l,1,self.d_state),self.D,self.chunk_size)
        y=self.norm(y.reshape(b,l,self.d_ssm),z)
        return self.out_proj(y)
