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

@contextmanager
def model_adapter(backbone, device):
    """ Build PlantCAD2 or Caduceus-PS from the Trainium port, with the CNN head's kernels """

    from reporter.trainium.caduceus.bridge import current_caduceus_ps, current_plantcad
    from reporter.trainium.common.reversal import native_reversals
    from reporter.trainium.head import neuron_cnn_head

    if backbone in ('plantcad2_small', 'plantcad2_medium', 'plantcad2_large'):
        mixer = current_plantcad
    elif backbone == 'caduceus_ps':
        mixer = current_caduceus_ps
    else:
        raise ValueError('The Caduceus adapter does not include ' + backbone)

    # Caduceus flips the sequence for its reverse-complement pass; the compiler takes
    # over ten minutes per shape on a plain flip, so `native_reversals` replaces it.
    with mixer(), neuron_cnn_head(), native_reversals():
        yield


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
