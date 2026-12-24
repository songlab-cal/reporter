"""Qualification-only bridge retaining the pinned PlantCAD2 modeling code.

The pinned fused-add/norm RCPS branch is retained. Selecting its unfused branch
changes channel handling in the published code and is not an equivalent port.
No production worker may use this bridge before complete device qualification.
"""
import contextlib,re,sys,types,importlib.machinery
import torch
from .ops import Mamba2,RMSNorm,add_norm,rms_norm_fn

class Unsupported(torch.nn.Module):
    def __init__(self,*args,**kwargs):
        raise ValueError('This native bridge only supports the pinned RCPS Mamba2 PlantCAD2 architecture')

class GenerationMixin:
    def generate(self,*args,**kwargs):
        raise ValueError('Generation is outside this feature-extraction adapter')

@contextlib.contextmanager
def mamba_operations(mamba=None):
    # `mamba` is the Mamba-1 mixer to expose; PlantCAD2 has none and leaves it unsupported
    if any(n=='mamba_ssm' or n.startswith('mamba_ssm.') for n in sys.modules):
        raise RuntimeError('Use a fresh process; an existing Mamba runtime cannot be replaced')
    leaves={
        'mamba_ssm.models.config_mamba':{'MambaConfig':Unsupported},
        'mamba_ssm.modules.mamba_simple':{'Mamba':mamba or Unsupported},
        'mamba_ssm.modules.mamba2':{'Mamba2':Mamba2},
        'mamba_ssm.modules.mha':{'MHA':Unsupported},
        'mamba_ssm.modules.mlp':{'GatedMLP':Unsupported},
        'mamba_ssm.modules.block':{'Block':Unsupported},
        'mamba_ssm.utils.generation':{'GenerationMixin':GenerationMixin},
        'mamba_ssm.ops.triton.layer_norm':{'RMSNorm':RMSNorm,'layer_norm_fn':add_norm,'rms_norm_fn':rms_norm_fn},
    }
    names=set(leaves)
    for name in list(names):
        parts=name.split('.')
        names.update('.'.join(parts[:j]) for j in range(1,len(parts)))
    for name in sorted(names,key=lambda n:n.count('.')):
        package=name not in leaves;m=types.ModuleType(name)
        m.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=package)
        if package:m.__path__=[]
        for key,value in leaves.get(name,{}).items():setattr(m,key,value)
        sys.modules[name]=m
        parent,_,child=name.rpartition('.')
        if parent:setattr(sys.modules[parent],child,m)
    try:yield
    finally:
        for name in sorted(names,key=lambda n:-n.count('.')):sys.modules.pop(name,None)

PINS={
 'plantcad2_small':('kuleshov-group/PlantCAD2-Small-l24-d0768','f756c255cb76e9f538c3acec04acf4214ed03fb3',24,768),
 'plantcad2_medium':('kuleshov-group/PlantCAD2-Medium-l48-d1024','4ab46f3674701ed03d85bcf82c04e962fae6f38f',48,1024),
 'plantcad2_large':('kuleshov-group/PlantCAD2-Large-l48-d1536','f08004be336c6e1e25cb04b7a8920bf71da5358b',48,1536),
}

@contextlib.contextmanager
def current_plantcad():
    import reporter.models as models
    from reporter.models.caduceus import CaduceusBackbone,make_caduceus_tokenizer
    from reporter.models import resolve_backbone
    from transformers import AutoConfig,AutoModelForMaskedLM,AutoTokenizer
    class NativePlantCAD(CaduceusBackbone):
        def __init__(self,alias,*,dtype=torch.bfloat16,quantize=False,random_init=False):
            if quantize or random_init:raise ValueError('Only pinned pretrained PlantCAD2 is supported')
            block=resolve_backbone(alias);repo,revision,layers,width=PINS[alias]
            assert block['huggingface_id']==repo and block['revision']==revision
            cfg=AutoConfig.from_pretrained(repo,revision=revision,trust_remote_code=True)
            assert cfg.rcps and cfg.fused_add_norm and cfg.rms_norm and not cfg.residual_in_fp32
            assert cfg.bidirectional and cfg.bidirectional_strategy=='add' and cfg.bidirectional_weight_tie
            assert cfg.d_intermediate==0 and cfg.n_layer==layers and cfg.d_model==width
            assert cfg.ssm_cfg['d_state']==64 and cfg.ssm_cfg['d_conv']==4
            full,info=AutoModelForMaskedLM.from_pretrained(repo,revision=revision,config=cfg,trust_remote_code=True,
                    torch_dtype=dtype,output_loading_info=True)
            assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys'),info
            self.module=full.caduceus
            self.tokenizer=make_caduceus_tokenizer(AutoTokenizer.from_pretrained(repo,revision=revision,trust_remote_code=True))
            self.pad_to_multiple_of=int(block.get('pad_to_multiple_of',1));self.embedding_dim=2*width
            self._context_window=int(block['context_size'])
        def apply_lora(self,config):
            if config.dropout!=0:raise ValueError('Checkpoint recomputation requires the approved zero-dropout recipe')
            super().apply_lora(config)
            enable_checkpointing(self.module)
    old=models.FAMILY_TO_BACKBONE['caduceus']
    with mamba_operations():
        models.FAMILY_TO_BACKBONE['caduceus']=NativePlantCAD
        try:yield
        finally:models.FAMILY_TO_BACKBONE['caduceus']=old


PS_PIN=('kuleshov-group/caduceus-ps_seqlen-1k_d_model-118_n_layer-4_lr-8e-3','51d88e326c0fadb0dcc63efdd7345119ce672ce5',4,118)

def native_mamba():
    """ The published Mamba-1 mixer with its selective scan as a differentiable NKI recurrence """
    from torch.nn import functional as F
    from reporter.trainium.gamba.reference.mamba import Mamba as ReferenceMamba
    from reporter.trainium.gamba.mamba_scan import selective_scan
    class NativeMamba(ReferenceMamba):
        def forward(self,hidden_states,inference_params=None):
            if inference_params is not None:raise ValueError('Full-sequence feature extraction only')
            length=hidden_states.shape[1]
            x,z=self.in_proj(hidden_states).transpose(1,2).chunk(2,dim=1)
            x=self.act(self.conv1d(x)[...,:length])
            dt,B,C=torch.split(self.x_proj(x.transpose(1,2)),[self.dt_rank,self.d_state,self.d_state],dim=-1)
            dt=F.softplus(self.dt_proj(dt)).transpose(1,2)
            y=selective_scan(x,dt,-self.A_log.float().exp(),B.transpose(1,2),C.transpose(1,2),self.D.float(),z)
            return self.out_proj(y.transpose(1,2))
    return NativeMamba

@contextlib.contextmanager
def current_caduceus_ps():
    """ Caduceus-PS: the pinned RCPS Mamba-1 model, float32, with the mixer above """
    import reporter.models as models
    from reporter.models.caduceus import CaduceusBackbone,make_caduceus_tokenizer
    from reporter.models import resolve_backbone
    from transformers import AutoConfig,AutoModelForMaskedLM,AutoTokenizer
    class NativeCaduceusPS(CaduceusBackbone):
        def __init__(self,alias,*,dtype=torch.float32,quantize=False,random_init=False):
            if quantize or random_init:raise ValueError('Only pinned pretrained Caduceus-PS is supported')
            if dtype!=torch.float32:raise ValueError('Caduceus-PS runs in float32')
            block=resolve_backbone(alias);repo,revision,layers,width=PS_PIN
            assert alias=='caduceus_ps' and block['huggingface_id']==repo and block['revision']==revision
            cfg=AutoConfig.from_pretrained(repo,revision=revision,trust_remote_code=True)
            assert cfg.rcps and cfg.fused_add_norm and cfg.rms_norm and not cfg.residual_in_fp32
            assert cfg.bidirectional and cfg.bidirectional_strategy=='add' and cfg.bidirectional_weight_tie
            assert cfg.n_layer==layers and cfg.d_model==width
            assert cfg.ssm_cfg['d_state']==16 and cfg.ssm_cfg['d_conv']==4 and cfg.ssm_cfg['expand']==2
            full,info=AutoModelForMaskedLM.from_pretrained(repo,revision=revision,config=cfg,trust_remote_code=True,
                    torch_dtype=dtype,output_loading_info=True)
            # The checkpoint omits the tensors the model ties: the reverse mixer's projections and the LM head
            tied=re.compile(r'caduceus\.backbone\.layers\.\d+\.mixer\.submodule\.mamba_rev\.(in_proj|out_proj)\.(weight|bias)|lm_head\.lm_head\.weight')
            assert all(tied.fullmatch(name) for name in info['missing_keys']),info
            assert not info['unexpected_keys'] and not info.get('mismatched_keys'),info
            for layer in full.caduceus.backbone.layers:
                mixer=layer.mixer.submodule
                assert mixer.mamba_rev.in_proj.weight is mixer.mamba_fwd.in_proj.weight
                assert mixer.mamba_rev.out_proj.weight is mixer.mamba_fwd.out_proj.weight
            self.module=full.caduceus
            self.tokenizer=make_caduceus_tokenizer(AutoTokenizer.from_pretrained(repo,revision=revision,trust_remote_code=True))
            self.pad_to_multiple_of=int(block.get('pad_to_multiple_of',1));self.embedding_dim=2*width
            self._context_window=int(block['context_size'])
    old=models.FAMILY_TO_BACKBONE['caduceus']
    with mamba_operations(native_mamba()):
        models.FAMILY_TO_BACKBONE['caduceus']=NativeCaduceusPS
        try:yield
        finally:models.FAMILY_TO_BACKBONE['caduceus']=old


def enable_checkpointing(module):
    from torch.utils.checkpoint import checkpoint
    if any(isinstance(m,torch.nn.Dropout) and m.p for m in module.modules()):
        raise ValueError('Checkpoint recomputation requires the approved zero-dropout recipe')
    for layer in module.modules():
        if type(layer).__name__!='RCPSMambaBlock':continue
        if getattr(layer,'_reporter_checkpoint_wrapped',False):continue
        original=layer.forward
        def wrapped(hidden,residual=None,inference_params=None,_original=original,_layer=layer):
            # Recompute activations whenever a backward pass will run on the device, in
            # either mode; on the host, memory is not scarce outside training
            if not torch.is_grad_enabled() or (not _layer.training and hidden.device.type=='cpu'):
                return _original(hidden,residual,inference_params)
            return checkpoint(_original,hidden,residual,inference_params,use_reentrant=False,preserve_rng_state=False)
        layer.forward=wrapped
        layer._reporter_checkpoint_wrapped=True
