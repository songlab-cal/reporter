from transformers import PretrainedConfig


class CaduceusHFConfig(PretrainedConfig):
    model_type = "caduceus_custom"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)