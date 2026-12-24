"""The same AdamW equations with dynamic native step and learning-rate tensors."""
import torch

_AdamW = torch.optim.AdamW


class NativeAdamW(_AdamW):
    def __init__(self, *args, **kwargs):
        kwargs['foreach'] = True
        kwargs['capturable'] = True
        kwargs['lr'] = torch.as_tensor(kwargs.get('lr', 1e-3), device='neuron')
        super().__init__(*args, **kwargs)

    def load_state_dict(self, value):
        super().load_state_dict(value)
        for group in self.param_groups:
            group['capturable'] = True
            group['lr'] = torch.as_tensor(group['lr'], device='neuron')
            for parameter in group['params']:
                if 'step' in self.state[parameter]:
                    self.state[parameter]['step'] = self.state[parameter]['step'].to('neuron')
