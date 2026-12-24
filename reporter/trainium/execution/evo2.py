"""Scoped native execution adapters; no changes to REPORTER scientific source."""
from contextlib import contextmanager
import json,time,hashlib
from pathlib import Path
import torch

def adapter_identity():
    root=Path(__file__).resolve().parents[1]
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.py'))}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()

def tree_cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:tree_cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [tree_cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(tree_cpu(v) for v in value)
    return value

EVO2_ALIASES = ('evo2_1b', 'evo2_7b', 'evo2_7b_base')


@contextmanager
def model_adapter(backbone, device):
    """ Build Evo 2 from the Trainium port, with the CNN head's device kernels """

    from reporter.trainium.head import neuron_cnn_head

    if backbone not in EVO2_ALIASES:
        raise ValueError('The Evo 2 adapter does not include ' + backbone)

    import reporter.models as models
    from reporter.trainium.evo2.backbone import Evo2TrnBackbone

    on_device = str(device).startswith('neuron')

    class NativeEvo2(Evo2TrnBackbone):
        def __init__(self, *args, **kwargs):
            # The compiler cannot fuse the long Hyena filters; on the host the same
            # recurrence runs in chunks of 64 positions.
            super().__init__(*args, hcl_kernel='nki-scan' if on_device else 'chunked',
                             hcl_chunk=64, **kwargs)
            self.enable_activation_checkpointing()

            # Evo 2-1B and Evo 2-7B Base were trained with FP8 input projections, which
            # this package emulates. Refuse the device if its rounding is not exact.
            if on_device and self.uses_fp8:
                from reporter.trainium.evo2 import fp8

                fp8.verify(str(device))

            if on_device:
                # The fused SDPA backward fails on Neuron at longer sequence lengths,
                # so attention keeps its own matmul path there.
                from reporter.trainium.evo2.arc.attention import MHA

                for module in self.module.modules():
                    if isinstance(module, MHA):
                        module.use_sdpa = True

    original = models.FAMILY_TO_BACKBONE['evo2']
    models.FAMILY_TO_BACKBONE['evo2'] = NativeEvo2

    try:
        with neuron_cnn_head():
            yield
    finally:
        models.FAMILY_TO_BACKBONE['evo2'] = original

@contextmanager
def execution_adapter(telemetry=None):
    """Explicit optimizer mode and portable checkpoints on the native backend."""
    import torch_neuronx
    import reporter.experiments.engine as engine
    import reporter.experiments.validation as validation
    import reporter.experiments.transfer as transfer
    original_optimizer=torch.optim.AdamW
    original_autocast=engine._autocast
    original_save=engine.save_torch
    class NativeAdamW(original_optimizer):
        def __init__(self,*args,**kwargs):
            kwargs['foreach']=False;super().__init__(*args,**kwargs)
            self._reporter_previous_step=None;self._reporter_steps=0
        def step(self,*args,**kwargs):
            result=super().step(*args,**kwargs)
            torch_neuronx.synchronize()
            now=time.monotonic();self._reporter_steps+=1
            if telemetry:
                item={'optimizer_steps_in_process':self._reporter_steps,
                      'seconds_since_previous_complete_step':None if self._reporter_previous_step is None else now-self._reporter_previous_step,
                      'utc_epoch':time.time()}
                path=Path(telemetry);path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(item)+'\n');tmp.replace(path)
            self._reporter_previous_step=now
            return result
    def autocast(spec,device):return original_autocast(spec,str(device).split(':')[0])
    def save(path,value):return original_save(path,tree_cpu(value))
    patched=[]
    for module,name,value in [(engine,'_autocast',autocast),(validation,'_autocast',autocast),
                              (transfer,'_autocast',autocast),(engine,'save_torch',save),
                              (validation,'save_torch',save)]:
        if hasattr(module,name):patched.append((module,name,getattr(module,name)));setattr(module,name,value)
    torch.optim.AdamW=NativeAdamW
    try:yield
    finally:
        torch.optim.AdamW=original_optimizer
        for module,name,value in reversed(patched):setattr(module,name,value)
