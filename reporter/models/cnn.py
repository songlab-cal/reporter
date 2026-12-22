"""
Paper models: the six Species-Specific MLM Baselines (`mlm_baseline_*`)

CNN backbones loaded via the gated-CNN checkpoint pattern: dynamic import
of `model.py` + `config.json` + `model.safetensors` from a HF repo.
Houses the Species-Specific MLM Baselines.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from reporter.models import Backbone, register_backbone, resolve_backbone


@register_backbone
class CNNBackbone(Backbone):
    """
    CNN backbones loaded via the gated-CNN checkpoint pattern: dynamic import
    of `model.py` + `config.json` + `model.safetensors` from a HF repo.
    Currently houses the Species-Specific MLM Baselines; future CNN variants may
    reuse the same checkpoint layout.
    """

    FAMILY = "cnn"

    def __init__(
        self,
        alias: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        quantize: bool = False,
        random_init: bool = False,
    ) -> None:
        block = resolve_backbone(alias)
        huggingface_id = block.get("huggingface_id", alias)
        arch_overrides = block.get("arch_overrides") or None
        revision = block.get("revision")

        module, tokenizer = load_gated_cnn(
            huggingface_id, random_init=random_init, arch_overrides=arch_overrides, revision=revision,
        )

        if quantize and not random_init and not arch_overrides:
            quantize_gated_ffn(module, compute_dtype=dtype)
            # Linear4bit materializes its packed weights on transfer to CUDA.
            # Unlike the HF device_map loaders, this custom CNN starts on CPU.
            module.to("cuda")
            import peft

            module = peft.prepare_model_for_kbit_training(
                module, use_gradient_checkpointing=False
            )

        self.module = module
        self.tokenizer = tokenizer
        self.embedding_dim = int(module.config.hidden_size)
        self.pad_to_multiple_of = int(block.get("pad_to_multiple_of", 1))
        # reduce_window=True trims (context_size - 1) tokens total; half per side.
        self.crop_offset = max(int(getattr(module, "context_size", 1)) - 1, 0) // 2

    def flank_size(self, oligo_length: int) -> tuple[int, int]:
        del oligo_length  # valid-conv flank is the receptive-field radius, symmetric

        return (self.crop_offset, self.crop_offset)


class GatedCNNTokenizer:
    """
    Minimal tokenizer for the gated CNN's 6-char alphabet `{A C G T N -}`,
    with `-` as the pad token (id 5). Unrecognised characters map to `N`
    because the gated CNN model was pretrained on data containing N -- `N` is
    a legitimate "ambiguous base" token, not an "unknown" fallback in
    spirit.

    Returns a `(B, L)` LongTensor right-padded to the longest sequence.
    `max_length`, if given, truncates each sequence to that many tokens
    before padding.
    """

    pad_token_idx: int = 5

    _CHAR_TO_ID = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4, "-": 5}

    def __init__(self, num_tokens: int = 6) -> None:
        if num_tokens not in (5, 6):
            raise ValueError(f"Unsupported CNN vocabulary: {num_tokens}")
        self.pad_token_idx = num_tokens - 1
        self._CHAR_TO_ID = {**type(self)._CHAR_TO_ID, "-": self.pad_token_idx}

    def __call__(self, seqs: list[str], *, max_length: int | None = None) -> Tensor:
        char_to_id = self._CHAR_TO_ID
        unknown_token_idx = char_to_id["N"]

        encoded_seqs = [
            [char_to_id.get(char, unknown_token_idx) for char in seq.upper()] for seq in seqs
        ]

        if max_length is not None:
            encoded_seqs = [id_list[:max_length] for id_list in encoded_seqs]

        max_length = max((len(id_list) for id_list in encoded_seqs), default=0)

        for id_list in encoded_seqs:
            id_list.extend([self.pad_token_idx] * (max_length - len(id_list)))

        return torch.tensor(encoded_seqs, dtype=torch.long)


class GatedCNNConfig:
    """
    Minimal HF-compatible config for the gated CNN adapter

    Exposes `.hidden_size` for the trainer's dim probe, and a `to_dict()`
    method so peft's `BaseTuner.get_model_config` returns a real dict
    (peft then does `"_name_or_path" in model_config` on the result).
    """

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = int(hidden_size)

    def to_dict(self) -> dict[str, Any]:
        return {"hidden_size": self.hidden_size, "model_type": "gated-cnn"}


class GatedCNNBackboneAdapter(nn.Module):
    """
    Wraps a gated CNN so its forward returns an HF-`BaseModelOutput`-like object.

    Lets the existing `NBSequenceModel.forward()` (which reads
    `out.last_hidden_state`) accept the CNN with zero changes. The wrapped
    CNN's public hidden-state API is `model.encode(input_ids) -> (B, L, model_dim)`.
    The adapter also fakes a `.config.hidden_size` so the trainer can read
    `backbone.embedding_dim` uniformly across families.
    """

    def __init__(self, model: nn.Module, *, model_dim: int) -> None:
        super().__init__()
        self.model = model
        self.config = GatedCNNConfig(int(model_dim))
        # Receptive field of the wrapped CNN (0 for same-length stubs). With
        # reduce_window=True the CNN trims (context_size - 1) tokens total, so the
        # backbone's crop_offset is (context_size - 1) // 2 per side.
        self.context_size = int(getattr(model, "context_size", 0))

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        output_hidden_states: bool = False,
        **__: Any,
    ) -> Any:
        from transformers.modeling_outputs import BaseModelOutput

        hidden = self.model.encode(input_ids) # (B, L, model_dim)
        return BaseModelOutput(last_hidden_state=hidden)


def quantize_gated_ffn(
    adapter: nn.Module,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_type: str = "nf4",
    double_quant: bool = True,
) -> nn.Module:
    """
    In-place 4-bit quantize FFN linears (`layers.0` and `layers.2`) inside the gated CNN.

    Walks `adapter.model.submodules`, finds each block whose `.layers` is an
    `nn.Sequential(Linear, ReLU, Linear, LayerNorm)` (the `FFNBlock` pattern
    from the gated CNN), and swaps each of those two linears for a
    `bitsandbytes.nn.Linear4bit` carrying the original weights. Convs,
    embedding, and `output_layer` are left untouched. Returns the same
    adapter instance for call-chain ergonomics.
    """

    import bitsandbytes as bnb

    def _to_4bit(linear_layer: nn.Linear) -> bnb.nn.Linear4bit:
        new_module = bnb.nn.Linear4bit(
            linear_layer.in_features,
            linear_layer.out_features,
            bias=linear_layer.bias is not None,
            quant_type=quant_type,
            compute_dtype=compute_dtype,
            compress_statistics=double_quant,
        )
        new_module.weight.data = linear_layer.weight.data.clone()

        if linear_layer.bias is not None:
            new_module.bias = nn.Parameter(
                linear_layer.bias.data.clone(), requires_grad=linear_layer.bias.requires_grad
            )

        return new_module

    cnn = adapter.model

    if not hasattr(cnn, "submodules"):
        raise AttributeError("gated CNN missing `submodules` attribute; can't locate FFN blocks")

    quantized_count = 0

    for block in cnn.submodules:
        layers = getattr(block, "layers", None)

        if (
            isinstance(layers, nn.Sequential)
            and len(layers) >= 3
            and isinstance(layers[0], nn.Linear)
            and isinstance(layers[2], nn.Linear)
        ):
            layers[0] = _to_4bit(layers[0])
            layers[2] = _to_4bit(layers[2])
            quantized_count += 1

    if quantized_count == 0:
        import warnings

        warnings.warn(
            "quantize_gated_ffn matched no FFN blocks under adapter.model.submodules; "
            "model is unquantized. Did the gated CNN's FFNBlock structure change?",
            stacklevel=2,
        )

    return adapter


def load_gated_cnn(
    huggingface_id: str, *, random_init: bool = False, arch_overrides: dict[str, Any] | None = None,
    revision: str | None = None,
) -> tuple[nn.Module, GatedCNNTokenizer]:
    """
    Load the gated CNN backbone family from HF (custom `model.py` + safetensors).

    Runs with `reduce_window=True` (valid convolution): the encoder emits only
    the central positions with full receptive-field coverage, so the output is
    shorter than the input by `context_size - 1` tokens. Callers must splice a
    genomic flank of at least `(context_size - 1) // 2` bp per side (see
    `Backbone.flank_size`) or the output is empty. State-dict keys are
    unaffected by `reduce_window` so weights load cleanly when `random_init=False`.

    `arch_overrides` is merged into the HF config dict, letting smaller variants
    instantiate the same CNN class with fewer blocks. Pretrained weights only
    fit the default architecture, so any arch override forces random init.

    `huggingface_id` may also be a local directory holding the same three files
    (`model.py`, `config.json`, `model.safetensors`), which is what
    `phylogpn/scripts/package_model_for_hf.py` stages. Locally-staged weights have no
    Hub revision to pin, so `revision` must be unset for them.
    """

    import importlib.util
    import inspect
    import json

    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    local_dir = Path(huggingface_id)
    checkpoint_is_local = local_dir.is_dir()

    if checkpoint_is_local and revision is not None:
        raise ValueError(
            f"load_gated_cnn: {huggingface_id!r} is a local directory, which carries no Hub "
            f"revision, but revision={revision!r} was pinned"
        )

    def fetch(filename: str) -> str:
        if checkpoint_is_local:
            local_path = local_dir / filename

            if not local_path.is_file():
                raise FileNotFoundError(f"load_gated_cnn: {local_path} missing from the staged checkpoint")

            return str(local_path)

        return hf_hub_download(repo_id=huggingface_id, filename=filename, revision=revision)

    model_py = fetch("model.py")
    config_json = fetch("config.json")

    spec = importlib.util.spec_from_file_location("_gated_cnn_module", model_py)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not create module spec from {model_py!r}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = json.loads(Path(config_json).read_text())
    config.pop("training", None)
    config.pop("tokenization", None)
    config.pop("model_class", None)
    config.pop("context_size", None)
    config["reduce_window"] = True

    if arch_overrides:
        config.update(arch_overrides)
        random_init = True

    # Some repositories ship configs with prediction-head fields
    # and alternate-name keys (`num_heads`, `head_name`/`head_names`, `kernel_sizes`)
    # that their own `CNN.__init__` does not accept. We only use the encoder trunk,
    # so keep just the keys the constructor declares (unless it takes `**kwargs`).
    signature = inspect.signature(module.CNN.__init__)
    takes_var_keyword = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    )

    if not takes_var_keyword:
        accepted_key_set = {name for name in signature.parameters if name != "self"}
        config = {key: value for key, value in config.items() if key in accepted_key_set}

    cnn = module.CNN(**config)

    if not random_init:
        weights_path = fetch("model.safetensors")
        sd = load_file(weights_path)
        # strict=False so distillation-head weights (present in the checkpoint but
        # not built here) are ignored. But MISSING encoder params mean the trunk
        # would be partially random -- fail loudly rather than train on garbage.
        load_result = cnn.load_state_dict(sd, strict=False)

        if load_result.missing_keys:
            raise RuntimeError(
                f"load_gated_cnn: {len(load_result.missing_keys)} encoder params missing from the "
                f"{huggingface_id} checkpoint (first: {load_result.missing_keys[:3]}); refusing to "
                f"train on partially-random weights"
            )

        if load_result.unexpected_keys:
            print(f"load_gated_cnn: ignoring {len(load_result.unexpected_keys)} checkpoint keys not in "
                f"the encoder (e.g. distillation head) for {huggingface_id}\n")

    model_dim = int(getattr(cnn, "model_dim", config.get("model_dim", 0)))

    if model_dim <= 0:
        raise ValueError(f"could not determine model_dim from CNN or config (got {model_dim!r})")

    # APES has five embeddings and shares N with padding; historical MLMs have six.
    num_tokens = getattr(getattr(cnn, "embedding", None), "num_embeddings", 6)
    return GatedCNNBackboneAdapter(cnn, model_dim=model_dim), GatedCNNTokenizer(num_tokens)
