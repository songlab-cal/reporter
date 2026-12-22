from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from reporter.models import (
    LoRAConfig,
    MeanPoolHead,
    S2FModel,
    apply_lora,
    resolve_backbone,
)


def _make_dummy_gated_cnn(
    *,
    model_dim: int = 8,
    num_stacks: int = 1,
    num_blocks_per_stack: int = 1,
    kernel_size: int = 3,
) -> nn.Module:
    """ Build a gated-CNN-shaped stand-in: an `encode(input_ids) -> (B, L, D)` module.

    Mirrors the real CNN's submodule structure so target-module regexes
    written for the real model also match the stub.
    """

    class _FFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(model_dim, model_dim * 2), # layers.0
                nn.ReLU(),
                nn.Linear(model_dim * 2, model_dim), # layers.2
                nn.LayerNorm(model_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers(x)

    class _Conv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.filter_conv = nn.Conv1d(model_dim, model_dim, kernel_size, padding="same")
            self.gate_conv = nn.Conv1d(model_dim, model_dim, kernel_size, padding="same")
            self.layer_norm = nn.LayerNorm(model_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xt = x.swapaxes(1, 2)
            out = self.filter_conv(xt) * torch.sigmoid(self.gate_conv(xt))
            return self.layer_norm(out.swapaxes(1, 2))

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(6, model_dim)
            sub_list: list[nn.Module] = []
            for _ in range(num_stacks * num_blocks_per_stack):
                sub_list.append(_Conv())
                sub_list.append(_FFN())
            self.submodules = nn.Sequential(*sub_list)
            self.output_layer = nn.Linear(model_dim, 4)

        def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
            x = self.embedding(input_ids)
            for sub in self.submodules:
                x = sub(x)
            return x

    return _Stub()


# ----------------------------------------------------------------------------
# Fixtures: tiny BertModel + char-level tokenizer for fast offline tests.
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_backbone() -> nn.Module:
    from transformers import BertConfig, BertModel

    config = BertConfig(
        vocab_size=16,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    return BertModel(config)


@pytest.fixture(scope="module")
def tiny_tokenizer():
    from tokenizers import Regex, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "A": 4, "C": 5, "G": 6, "T": 7}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Split(pattern=Regex("."), behavior="isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


# ----------------------------------------------------------------------------
# Registry + quantization
# ----------------------------------------------------------------------------


def test_resolve_backbone_has_nt_v3_entries() -> None:
    for alias in [
        "ntv3_8m",
        "ntv3_100m",
        "ntv3_650m",
    ]:
        assert resolve_backbone(alias)["huggingface_id"].startswith("InstaDeepAI/NTv3_")


# ----------------------------------------------------------------------------
# MeanPoolHead
# ----------------------------------------------------------------------------


def test_meanpool_head_matches_manual_masked_mean() -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 5, 32)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    head = MeanPoolHead(32, output_dim=1)
    manual = torch.stack([hidden[0].mean(dim=0), hidden[1, :3].mean(dim=0)])
    expected = head.output_layer(manual)
    torch.testing.assert_close(head(hidden, mask), expected, atol=1e-6, rtol=1e-6)


def test_meanpool_head_handles_all_zero_mask_without_nan() -> None:
    head = MeanPoolHead(32, output_dim=1)
    hidden = torch.randn(1, 5, 32)
    mask = torch.zeros(1, 5)
    out = head(hidden, mask)
    assert torch.isfinite(out).all()


def test_meanpool_head_out_dim_shape() -> None:
    head = MeanPoolHead(32, output_dim=4)
    out = head(torch.randn(3, 7, 32), torch.ones(3, 7))
    assert out.shape == (3, 4)


# ----------------------------------------------------------------------------
# S2FModel: tokenize + forward
# ----------------------------------------------------------------------------


def test_tokenize_pads_to_longest(tiny_backbone, tiny_tokenizer) -> None:
    model = S2FModel(tiny_backbone, tiny_tokenizer, MeanPoolHead(32, output_dim=1))
    out = model.tokenize(["ACGT", "ACGTACGT"])
    assert set(out.keys()) >= {"input_ids", "attention_mask"}
    assert out["input_ids"].shape == (2, 8)
    assert out["attention_mask"].tolist() == [
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ]


def test_sequence_model_forward_shape(tiny_backbone, tiny_tokenizer) -> None:
    model = S2FModel(tiny_backbone, tiny_tokenizer, MeanPoolHead(32, output_dim=1))
    out = model.tokenize(["ACGT", "ACGTACGT"])
    pred = model(out["input_ids"], out["attention_mask"])
    assert pred.shape == (2, 1)


def test_sequence_model_forward_out_dim_k(tiny_backbone, tiny_tokenizer) -> None:
    model = S2FModel(tiny_backbone, tiny_tokenizer, MeanPoolHead(32, output_dim=3))
    out = model.tokenize(["ACGT", "ACGTAC"])
    assert model(out["input_ids"], out["attention_mask"]).shape == (2, 3)


# ----------------------------------------------------------------------------
# apply_lora
# ----------------------------------------------------------------------------


def test_apply_lora_reduces_trainable_params(tiny_backbone) -> None:
    backbone = deepcopy(tiny_backbone)
    num_total = sum(p.numel() for p in backbone.parameters())
    lora_model = apply_lora(backbone, LoRAConfig(adapter_size=4))
    num_trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    assert 0 < num_trainable < num_total
    assert num_trainable < num_total * 0.05


def test_apply_lora_freezes_backbone_grad_flows_lora_only(
    tiny_backbone, tiny_tokenizer
) -> None:
    backbone = apply_lora(deepcopy(tiny_backbone), LoRAConfig(adapter_size=4))
    model = S2FModel(backbone, tiny_tokenizer, MeanPoolHead(32, output_dim=1))
    out = model.tokenize(["ACGT", "ACGTAC"])
    model(out["input_ids"], out["attention_mask"]).sum().backward()

    lora_named = [(n, p) for n, p in model.named_parameters() if "lora_" in n]
    head_named = [(n, p) for n, p in model.named_parameters() if n.startswith("head.")]
    others = [
        p for n, p in model.named_parameters()
        if "lora_" not in n and not n.startswith("head.")
    ]

    assert lora_named, "no lora_ parameters found after apply_lora"
    assert all(p.requires_grad and p.grad is not None for _, p in lora_named)
    assert head_named and all(p.requires_grad and p.grad is not None for _, p in head_named)
    assert all(not p.requires_grad for p in others)


def test_end_to_end_with_negative_binomial_loss(tiny_backbone, tiny_tokenizer) -> None:
    from reporter.losses import negative_binomial_loss

    backbone = apply_lora(deepcopy(tiny_backbone), LoRAConfig(adapter_size=4))
    model = S2FModel(backbone, tiny_tokenizer, MeanPoolHead(32, output_dim=1))
    out = model.tokenize(["ACGT", "ACGTAC"])
    log_p = model(out["input_ids"], out["attention_mask"]).squeeze(-1)
    assert log_p.shape == (2,)

    x = torch.tensor([10.0, 20.0])
    y = torch.tensor([3, 5])
    loss = negative_binomial_loss(x, y, log_p).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_apply_lora_accepts_regex_string_target_modules(tiny_backbone) -> None:
    """ LoRAConfig.target_modules accepts a regex string, passed through to peft. """

    backbone = deepcopy(tiny_backbone)
    num_total = sum(p.numel() for p in backbone.parameters())
    config = LoRAConfig(adapter_size=4, target_modules=r".*\.(query|value)$")
    lora_model = apply_lora(backbone, config)
    num_trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    assert 0 < num_trainable < num_total


def test_adapter_save_load_roundtrip(tmp_path, tiny_backbone, tiny_tokenizer) -> None:
    from peft import PeftModel

    base = deepcopy(tiny_backbone)
    lora_model = apply_lora(base, LoRAConfig(adapter_size=4))
    lora_model.save_pretrained(tmp_path / "adapter")
    lora_model.eval()  # disable Bert dropout for value comparison

    enc = tiny_tokenizer(["ACGT"], padding=True, return_tensors="pt")
    with torch.no_grad():
        ref = lora_model(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        ).last_hidden_state

    fresh = deepcopy(tiny_backbone)
    reloaded = PeftModel.from_pretrained(fresh, str(tmp_path / "adapter"))
    reloaded.eval()
    with torch.no_grad():
        got = reloaded(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        ).last_hidden_state

    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


# ----------------------------------------------------------------------------
# Real-model smoke test (slow, network-bound; skipped by default)
# ----------------------------------------------------------------------------


@pytest.mark.slow
def test_load_real_nt_v3_smoke() -> None:
    """Real NT-v3 load + forward; needs --runslow, network, and HF auth (gated model)."""

    from reporter.models import NTV3Backbone

    handler = NTV3Backbone("nt-v3-50m", dtype=torch.float32)
    input_ids = handler.tokenizer(["ACGT"])
    attention_mask = (input_ids != handler.tokenizer.pad_token_idx).long()

    with torch.no_grad():
        out = handler.module(input_ids=input_ids, attention_mask=attention_mask)

    assert out.last_hidden_state.shape[0] == 1
    assert out.last_hidden_state.shape[-1] == handler.embedding_dim


# ----------------------------------------------------------------------------
# GatedCNNTokenizer tests
# ----------------------------------------------------------------------------


def test_gated_cnn_tokenizer_basic_alphabet_mapping() -> None:
    from reporter.models import GatedCNNTokenizer

    tok = GatedCNNTokenizer()
    enc = tok(["ACGTN-"])
    assert enc.tolist() == [[0, 1, 2, 3, 4, 5]]


def test_gated_cnn_tokenizer_pads_shorter_to_longest() -> None:
    from reporter.models import GatedCNNTokenizer

    tok = GatedCNNTokenizer()
    enc = tok(["ACGT", "ACGTACGT"])
    assert enc.shape == (2, 8)
    assert enc[0].tolist() == [0, 1, 2, 3, 5, 5, 5, 5]
    assert enc[1].tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


def test_gated_cnn_tokenizer_truncates_to_max_length() -> None:
    from reporter.models import GatedCNNTokenizer

    tok = GatedCNNTokenizer()
    enc = tok(["A" * 100], max_length=10)
    assert enc.shape == (1, 10)


def test_gated_cnn_tokenizer_lowercase_and_unknown_become_n() -> None:
    from reporter.models import GatedCNNTokenizer

    tok = GatedCNNTokenizer()
    enc = tok(["acgtxYz"])
    # uppercases internally; X/Y/Z and any non-alphabet char map to N=4
    assert enc.tolist() == [[0, 1, 2, 3, 4, 4, 4]]


def test_gated_cnn_tokenizer_pad_token_idx_is_5() -> None:
    from reporter.models import GatedCNNTokenizer

    assert GatedCNNTokenizer().pad_token_idx == 5


# ----------------------------------------------------------------------------
# GatedCNNBackboneAdapter
# ----------------------------------------------------------------------------


def test_gated_cnn_backbone_adapter_forward_returns_base_model_output() -> None:
    from transformers.modeling_outputs import BaseModelOutput

    from reporter.models import GatedCNNBackboneAdapter

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    input_ids = torch.zeros(2, 16, dtype=torch.long)
    out = adapter(input_ids=input_ids, attention_mask=None)
    assert isinstance(out, BaseModelOutput)
    assert out.last_hidden_state.shape == (2, 16, 8)


def test_gated_cnn_backbone_adapter_config_exposes_hidden_size() -> None:
    from reporter.models import GatedCNNBackboneAdapter

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    assert getattr(adapter.config, "hidden_size", None) == 8


def test_gated_cnn_backbone_adapter_config_to_dict_for_peft_save() -> None:
    """ peft's save_pretrained calls config.to_dict() then does `key in result` """

    from reporter.models import GatedCNNBackboneAdapter

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    config_dict = adapter.config.to_dict()
    assert isinstance(config_dict, dict)
    assert config_dict["hidden_size"] == 8
    assert "_name_or_path" in config_dict or "_name_or_path" not in config_dict


def test_gated_cnn_backbone_adapter_ignores_attention_mask() -> None:
    """ The CNN itself doesn't take an attention_mask; the adapter must drop it. """

    from reporter.models import GatedCNNBackboneAdapter

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    input_ids = torch.zeros(2, 16, dtype=torch.long)
    mask = torch.ones(2, 16, dtype=torch.long)
    out = adapter(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)
    assert out.last_hidden_state.shape == (2, 16, 8)


# ----------------------------------------------------------------------------
# load_gated_cnn
# ----------------------------------------------------------------------------


def testload_gated_cnn_from_mocked_hf(monkeypatch, tmp_path) -> None:
    """ End-to-end load-and-forward, with hf_hub_download faked to return local stub files. """

    from safetensors.torch import save_file

    from reporter.models import GatedCNNBackboneAdapter, load_gated_cnn

    model_py = tmp_path / "model.py"
    model_py.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "\n"
        "class CNN(nn.Module):\n"
        "    def __init__(self, model_dim=8, reduce_window=True, **__):\n"
        "        super().__init__()\n"
        "        self.model_dim = model_dim\n"
        "        self.reduce_window = reduce_window\n"
        "        self.embedding = nn.Embedding(6, model_dim)\n"
        "        self.output_layer = nn.Linear(model_dim, 4)\n"
        "\n"
        "    def encode(self, x):\n"
        "        return self.embedding(x)\n"
        "\n"
        "    def forward(self, x):\n"
        "        return self.output_layer(self.encode(x))\n"
    )

    config_json = tmp_path / "config.json"
    config_json.write_text('{"model_dim": 8, "reduce_window": true, "training": {"epoch": 0}}')

    weights_path = tmp_path / "model.safetensors"
    sd = {
        "embedding.weight": torch.randn(6, 8),
        "output_layer.weight": torch.randn(4, 8),
        "output_layer.bias": torch.randn(4),
    }
    save_file(sd, str(weights_path))

    name_to_path = {
        "model.py": str(model_py),
        "config.json": str(config_json),
        "model.safetensors": str(weights_path),
    }

    def fake_download(repo_id, filename, **__):
        assert repo_id == "songlab/mlm-baseline-hg38"
        return name_to_path[filename]

    monkeypatch.setattr("reporter.models.hf_hub_download", fake_download, raising=False)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    adapter, tokenizer = load_gated_cnn("songlab/mlm-baseline-hg38", random_init=False)

    assert isinstance(adapter, GatedCNNBackboneAdapter)
    assert adapter.config.hidden_size == 8
    # reduce_window is overridden to True at load time (valid-conv: emit only the
    # central, fully-contextualized positions).
    assert adapter.model.reduce_window is True

    input_ids = tokenizer(["ACGTACGT"], max_length=64)
    out = adapter(input_ids=input_ids, attention_mask=None)
    assert out.last_hidden_state.shape == (1, 8, 8)


def test_cnn_model_usesload_gated_cnn(monkeypatch) -> None:
    """ Constructing a `CNNBackbone` triggers `load_gated_cnn`, not `AutoModel`. """

    from reporter.models import CNNBackbone, GatedCNNBackboneAdapter, GatedCNNTokenizer

    called = {"gated_cnn": 0, "auto": 0}

    def fake_gated_loader(huggingface_id, *, random_init=False, arch_overrides=None, revision=None):
        called["gated_cnn"] += 1
        cnn = nn.Module()
        cnn.encode = lambda x: torch.zeros(x.shape[0], x.shape[1], 4)  # noqa: ARG005
        cnn.reduce_window = False

        return GatedCNNBackboneAdapter(cnn, model_dim=4), GatedCNNTokenizer()

    def fake_auto_loader(*_, **__):
        called["auto"] += 1
        raise AssertionError("AutoModel must NOT be called for family=cnn")

    monkeypatch.setattr("reporter.models.cnn.load_gated_cnn", fake_gated_loader)
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", fake_auto_loader)
    monkeypatch.setattr(
        "reporter.models.cnn.resolve_backbone",
        lambda name, config=None: {"family": "cnn", "huggingface_id": "owner/repo"},
    )

    handler = CNNBackbone("my-gated-cnn")
    assert isinstance(handler.module, GatedCNNBackboneAdapter)
    assert isinstance(handler.tokenizer, GatedCNNTokenizer)
    assert called == {"gated_cnn": 1, "auto": 0}


def test_cnn_backbone_crop_offset_and_flank_size(monkeypatch) -> None:
    """ CNN crop_offset = (context_size-1)//2; flank_size is that radius. """

    from reporter.models import CNNBackbone, GatedCNNBackboneAdapter, GatedCNNTokenizer

    def fake_gated_loader(huggingface_id, *, random_init=False, arch_overrides=None, revision=None):
        cnn = nn.Module()
        cnn.encode = lambda x: torch.zeros(x.shape[0], x.shape[1], 4)  # noqa: ARG005
        cnn.reduce_window = True
        cnn.context_size = 1549

        return GatedCNNBackboneAdapter(cnn, model_dim=4), GatedCNNTokenizer()

    monkeypatch.setattr("reporter.models.cnn.load_gated_cnn", fake_gated_loader)
    monkeypatch.setattr(
        "reporter.models.cnn.resolve_backbone",
        lambda name, config=None: {"family": "cnn", "huggingface_id": "owner/repo"},
    )

    handler = CNNBackbone("my-gated-cnn")
    assert handler.crop_offset == 774  # (1549 - 1) // 2
    assert handler.flank_size(200) == (774, 774)  # symmetric receptive-field radius
    assert handler.flank_size(20) == (774, 774)


def test_ntv3_flank_size_fills_window_exactly() -> None:
    """ NTv3 flank_size fills the context window exactly, asymmetric for odd totals. """

    from reporter.models import NTV3Backbone

    bb = NTV3Backbone.__new__(NTV3Backbone)
    bb._context_window = 1024
    bb.pad_to_multiple_of = 128
    # even total: symmetric, oligo + left + right == window
    assert bb.flank_size(200) == (412, 412)
    assert 200 + 412 + 412 == 1024
    # odd total: the extra bp goes right, still fills the window exactly
    assert bb.flank_size(161) == (431, 432)
    assert 161 + 431 + 432 == 1024
    assert bb.flank_size(1024) == (0, 0)  # oligo fills the window
    assert bb.flank_size(2000) == (0, 0)

    bb._context_window = 0
    assert bb.flank_size(200) == (0, 0)  # unknown window -> no flank


def test_baseline_backbone_no_crop_no_flank(monkeypatch) -> None:
    """ Baseline inherits the base seam: no crop, no required flank. """

    from reporter.models import BaselineEmbedding

    monkeypatch.setattr(
        "reporter.models.baseline.resolve_backbone",
        lambda name, config=None: {"family": "baseline-embedding", "embedding_dim": 8},
    )

    bb = BaselineEmbedding("test")
    assert bb.crop_offset == 0
    assert bb.flank_size(200) == (0, 0)


def test_backbone_for_alias_defaults_to_ntv3_backbone_when_family_missing(monkeypatch) -> None:
    """ An entry without `family:` still routes through `NTV3Backbone`. """

    class _FakeConfig:
        hidden_size = 64

    class _FakeBackbone:
        config = _FakeConfig()

    class _FakeHFTokenizer:
        pad_token_id = 3

    sentinel_backbone = _FakeBackbone()
    sentinel_tokenizer = _FakeHFTokenizer()

    monkeypatch.setattr(
        "transformers.AutoModel.from_pretrained",
        lambda *args, **kwargs: sentinel_backbone,
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: sentinel_tokenizer,
    )
    # Patch both the factory's lookup (re-exported in `models/__init__.py`)
    # and the per-subclass site where `NTV3Backbone.__init__` actually
    # reads it via `from reporter.models import resolve_backbone`.
    fake_resolve = lambda name, config=None: {"huggingface_id": "fake/hf-id"}  # noqa: E731
    monkeypatch.setattr("reporter.models.resolve_backbone", fake_resolve)
    monkeypatch.setattr("reporter.models.ntv3.resolve_backbone", fake_resolve)

    from reporter.models import NTV3Backbone, backbone_for_alias

    assert backbone_for_alias("fake-hf") is NTV3Backbone

    handler = NTV3Backbone("fake-hf")
    assert handler.module is sentinel_backbone
    # The tokenizer is wrapped in our minimal protocol; pad_token_idx is
    # copied from the underlying HF tokenizer's pad_token_id.
    assert handler.tokenizer.pad_token_idx == 3


# ----------------------------------------------------------------------------
# quantize_gated_ffn
# ----------------------------------------------------------------------------


def testquantize_gated_ffn_replaces_layers_0_and_2() -> None:
    """ `quantize_gated_ffn` swaps fc1/fc2 (layers.0 and layers.2) for Linear4bit. """

    pytest.importorskip("bitsandbytes")
    import bitsandbytes as bnb

    from reporter.models import GatedCNNBackboneAdapter, quantize_gated_ffn

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)

    quantize_gated_ffn(adapter)

    swapped = [n for n, m in adapter.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
    untouched_linears = [
        n for n, m in adapter.named_modules()
        if isinstance(m, nn.Linear) and not isinstance(m, bnb.nn.Linear4bit)
    ]
    assert any(".layers.0" in n for n in swapped)
    assert any(".layers.2" in n for n in swapped)
    assert any(n.endswith("output_layer") for n in untouched_linears)


def test_apply_lora_on_cadd_with_regex_target_and_quantization() -> None:
    """ End-to-end: stub gated CNN adapter -> quantize_gated_ffn -> apply_lora -> LoRA params present. """

    pytest.importorskip("bitsandbytes")

    from reporter.models import GatedCNNBackboneAdapter, quantize_gated_ffn

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=1, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)
    quantize_gated_ffn(adapter)

    lora_model = apply_lora(
        adapter,
        LoRAConfig(adapter_size=4, target_modules=r".*\.layers\.[02]$"),
    )
    lora_named = [n for n, _ in lora_model.named_parameters() if "lora_" in n]
    assert lora_named, "no lora_ parameters created on gated CNN FFN linears"


def test_apply_lora_on_cadd_targets_both_convs_and_ffn() -> None:
    """ With the conv+FFN regex, LoRA is injected into filter_conv, gate_conv, and layers.0/2 """

    from reporter.models import GatedCNNBackboneAdapter

    cnn = _make_dummy_gated_cnn(model_dim=8, num_stacks=1, num_blocks_per_stack=2, kernel_size=3)
    adapter = GatedCNNBackboneAdapter(cnn, model_dim=8)

    lora_model = apply_lora(
        adapter,
        LoRAConfig(
            adapter_size=4,
            target_modules=r".*\.submodules\.\d+\.(layers\.[02]|filter_conv|gate_conv)$",
        ),
    )
    lora_parents = {n.rsplit(".lora_", 1)[0] for n, _ in lora_model.named_parameters() if ".lora_" in n}
    assert any(n.endswith(".filter_conv") for n in lora_parents), "filter_conv not LoRA-adapted"
    assert any(n.endswith(".gate_conv") for n in lora_parents), "gate_conv not LoRA-adapted"
    assert any(n.endswith(".layers.0") for n in lora_parents), "FFN fc1 (layers.0) not LoRA-adapted"
    assert any(n.endswith(".layers.2") for n in lora_parents), "FFN fc2 (layers.2) not LoRA-adapted"


# ----------------------------------------------------------------------------
# BaselineEmbedding
# ----------------------------------------------------------------------------


def test_baseline_embedding_model_is_deterministic_per_seed(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding

    monkeypatch.setattr(
        "reporter.models.baseline.resolve_backbone",
        lambda name, config=None: {"family": "baseline-embedding", "embedding_dim": 64, "seed": 7},
    )

    a = BaselineEmbedding("test")
    b = BaselineEmbedding("test")
    torch.testing.assert_close(
        a.module.embedding.weight, b.module.embedding.weight
    )


def test_baseline_embedding_model_different_seeds_diverge(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding

    def fake_resolve(name, config=None):
        return {"family": "baseline-embedding", "embedding_dim": 64, "seed": int(name)}

    monkeypatch.setattr("reporter.models.baseline.resolve_backbone", fake_resolve)

    a = BaselineEmbedding("7")
    b = BaselineEmbedding("13")
    assert not torch.allclose(a.module.embedding.weight, b.module.embedding.weight)


def test_backbone_pad_to_multiple_of_defaults_to_one(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding

    monkeypatch.setattr(
        "reporter.models.baseline.resolve_backbone",
        lambda name, config=None: {"family": "baseline-embedding", "embedding_dim": 64},
    )

    assert BaselineEmbedding("test").pad_to_multiple_of == 1


def test_backbone_pad_to_multiple_of_read_from_config(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding

    monkeypatch.setattr(
        "reporter.models.baseline.resolve_backbone",
        lambda name, config=None: {
            "family": "baseline-embedding", "embedding_dim": 64, "pad_to_multiple_of": 8,
        },
    )

    assert BaselineEmbedding("test").pad_to_multiple_of == 8


def test_baseline_embedding_backbone_is_frozen(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding

    monkeypatch.setattr(
        "reporter.models.baseline.resolve_backbone",
        lambda name, config=None: {"family": "baseline-embedding"},
    )

    handler = BaselineEmbedding("test")
    assert handler.embedding_dim == 512  # default

    for p in handler.module.parameters():
        assert p.requires_grad is False


def test_baseline_embedding_forward_shape(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding

    monkeypatch.setattr(
        "reporter.models.baseline.resolve_backbone",
        lambda name, config=None: {"family": "baseline-embedding", "embedding_dim": 32},
    )

    handler = BaselineEmbedding("test")
    seqs = ["ACGT", "ACGTAC"]
    input_ids = handler.tokenizer(seqs)
    out = handler.module(input_ids=input_ids)
    assert out.last_hidden_state.shape == (2, 6, 32)  # padded to 6 tokens


def test_baseline_embedding_tokenizer_dash_at_id_four() -> None:
    from reporter.models import baseline_tokenizer

    enc = baseline_tokenizer(["ACGT-"])  # ACGT- maps to 0,1,2,3,4
    assert enc.tolist() == [[0, 1, 2, 3, 4]]
    assert baseline_tokenizer.pad_token_idx == 4


def test_baseline_embedding_tokenizer_raises_on_unknown_char() -> None:
    """ Closed vocab -- `N` (or any non-`ACGT-` byte) raises, not silently mapped. """

    import pytest

    from reporter.models import baseline_tokenizer

    with pytest.raises(KeyError):
        baseline_tokenizer(["ACGTN"])


def test_backbone_for_alias_dispatches_baseline_embedding(monkeypatch) -> None:
    from reporter.models import BaselineEmbedding, backbone_for_alias

    monkeypatch.setattr(
        "reporter.models.resolve_backbone",
        lambda name, config=None: {"family": "baseline-embedding"},
    )
    assert backbone_for_alias("anything") is BaselineEmbedding


def test_head_registry_maps_names_to_heads() -> None:
    from reporter.models import CNNHead, HEAD_REGISTRY, MeanPoolHead

    assert set(HEAD_REGISTRY) >= {"cnn", "meanpool"}

    cnn_head = HEAD_REGISTRY["cnn"](input_dim=32, output_dim=5, kernel_size=8, hidden_dim=None)
    meanpool_head = HEAD_REGISTRY["meanpool"](input_dim=32, output_dim=5, kernel_size=8, hidden_dim=None)
    assert isinstance(cnn_head, CNNHead)
    assert isinstance(meanpool_head, MeanPoolHead)

    hidden = torch.randn(4, 12, 32)
    mask = torch.zeros(4, 12, dtype=torch.long)
    mask[:, 2:10] = 1
    assert cnn_head(hidden, mask).shape == (4, 5)
    assert meanpool_head(hidden, mask).shape == (4, 5)


def test_cnn_head_returns_batch_by_output_dim() -> None:
    from reporter.models import CNNHead

    torch.manual_seed(0)
    head = CNNHead(input_dim=32, output_dim=5, kernel_size=8)
    hidden = torch.randn(4, 12, 32)
    mask = torch.zeros(4, 12, dtype=torch.long)
    # Place the 8-token central window starting at index 2 for every row.
    mask[:, 2:10] = 1
    out = head(hidden, mask)
    assert out.shape == (4, 5)
    assert torch.isfinite(out).all()


def test_cnn_head_extracts_correct_central_window() -> None:
    """ Different start indices per row -- gather must pick the right slice. """

    from reporter.models import CNNHead, gather_central

    torch.manual_seed(0)
    head = CNNHead(input_dim=8, output_dim=2, kernel_size=4)
    hidden = torch.randn(3, 10, 8)
    mask = torch.zeros(3, 10, dtype=torch.long)
    starts = [0, 3, 6]

    for i, s in enumerate(starts):
        mask[i, s:s + 4] = 1

    manual = torch.stack([hidden[i, s:s + 4] for i, s in enumerate(starts)])
    via_gather = gather_central(hidden, mask, kernel_size=4)
    torch.testing.assert_close(via_gather, manual)

    out = head(hidden, mask)
    assert out.shape == (3, 2)


def test_backbone_for_alias_dispatches_hf_transformers_to_ntv3backbone() -> None:
    from reporter.models import NTV3Backbone, backbone_for_alias

    assert backbone_for_alias("ntv3_650m") is NTV3Backbone


def test_backbone_for_alias_dispatches_species_mlm_cnn() -> None:
    from reporter.models import CNNBackbone, backbone_for_alias

    assert backbone_for_alias("mlm_baseline_hg38") is CNNBackbone


def test_backbone_for_alias_raises_for_unknown_family(monkeypatch) -> None:
    import reporter.models as models
    fake_config = {"backbones": {"weird": {"huggingface_id": "x/y", "family": "made-up-family"}}}
    monkeypatch.setattr("reporter.config.load_config", lambda: fake_config)

    with pytest.raises(KeyError, match="made-up-family"):
        models.backbone_for_alias("weird")


# ----------------------------------------------------------------------------
# Scaffold-only backbones: factory dispatch + k-mer upsampling + raise
# ----------------------------------------------------------------------------


def _stub_yaml(alias: str, family: str, monkeypatch) -> None:
    """ Make `resolve_backbone(alias)` return a block with the given family """

    fake_config = {"backbones": {alias: {"huggingface_id": "fake/repo", "family": family}}}
    monkeypatch.setattr("reporter.config.load_config", lambda: fake_config)


def test_carbon_tokens_to_nucleotides() -> None:
    """ <dna> + K 6-mers + </dna> tokens -> 6K nucleotides (the head's resolution) """

    from reporter.models import CarbonBackbone

    handler = CarbonBackbone.__new__(CarbonBackbone)
    assert handler.tokens_to_nucleotides(2) == 0      # framing only
    assert handler.tokens_to_nucleotides(3) == 6      # one 6-mer
    assert handler.tokens_to_nucleotides(36) == 204   # 34 6-mers (200 bp padded to 204)


def test_carbon_hidden_states_upsamples_to_nucleotides(monkeypatch) -> None:
    """ hidden_states drops the 2 framing tokens and repeats each 6-mer embedding 6x """

    import reporter.models as models
    from reporter.models import CarbonBackbone

    # (B=1, T=4, D=2): tokens [<dna>, k0, k1, </dna>].
    fake_hidden = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [9.0, 9.0]]])
    monkeypatch.setattr(models, "default_extract_hidden", lambda *a, **k: fake_hidden)

    handler = CarbonBackbone.__new__(CarbonBackbone)
    out = handler.hidden_states(None, torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.long))

    # framing stripped -> [k0, k1]; each repeated 6x -> 12 nucleotide positions
    assert out.shape == (1, 12, 2)
    assert torch.allclose(out[0, :6], torch.tensor([1.0, 1.0]).expand(6, 2))
    assert torch.allclose(out[0, 6:], torch.tensor([2.0, 2.0]).expand(6, 2))


def test_carbon_tokenizer_frames_and_pads_to_6mer() -> None:
    """ make_carbon_tokenizer wraps in <dna>...</dna> and right-pads to a multiple of 6 """

    from reporter.models.carbon import make_carbon_tokenizer

    captured = {}

    class FakeTokenizer:
        pad_token_id = 7

        def __call__(self, texts, **kwargs):
            captured["texts"] = texts
            captured["kwargs"] = kwargs
            return {"input_ids": torch.zeros(len(texts), 3, dtype=torch.long)}

    tokenize = make_carbon_tokenizer(FakeTokenizer())
    tokenize(["ACGTACGT", "ACG"])  # lengths 8 -> pad 4 ; 3 -> pad 3

    assert captured["texts"] == ["<dna>ACGTACGTAAAA</dna>", "<dna>ACGAAA</dna>"]
    assert captured["kwargs"]["add_special_tokens"] is False
    assert tokenize.pad_token_idx == 7


def test_backbone_for_alias_dispatches_carbon(monkeypatch) -> None:
    from reporter.models import CarbonBackbone, backbone_for_alias

    _stub_yaml("carbon-stub", "carbon", monkeypatch)
    assert backbone_for_alias("carbon-stub") is CarbonBackbone


def test_evo2_tokens_to_nucleotides_is_identity() -> None:
    """ Byte-level / 1 nt = 1 token: inherits the default identity from Backbone """

    from reporter.models import Evo2Backbone

    handler = Evo2Backbone.__new__(Evo2Backbone)
    assert handler.tokens_to_nucleotides(6) == 6
    assert handler.tokens_to_nucleotides(42) == 42


def test_evo2_backbone_requires_cuda(monkeypatch) -> None:
    from reporter.models import Evo2Backbone

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        Evo2Backbone("evo2_7b")


def test_backbone_for_alias_dispatches_evo2(monkeypatch) -> None:
    from reporter.models import Evo2Backbone, backbone_for_alias

    _stub_yaml("evo2-stub", "evo2", monkeypatch)
    assert backbone_for_alias("evo2-stub") is Evo2Backbone


@pytest.mark.slow
def test_gpn_backbone_loads_and_applies_lora() -> None:
    """ GPN loads via gpn.model + AutoModelForMaskedLM; LoRA targets its conv/ffn. """

    import torch

    from reporter.models import GPNBackbone, LoRAConfig, resolve_backbone

    block = resolve_backbone("gpn_brassicales")
    backbone = GPNBackbone("gpn_brassicales")

    assert backbone.embedding_dim == 512
    assert backbone.crop_offset == 0
    left_flank, right_flank = backbone.flank_size(200)
    assert left_flank + 200 + right_flank == 512   # same-length: fills the window

    backbone.apply_lora(LoRAConfig(adapter_size=8, target_modules=block["lora_target_modules"]))
    lora_params = sum(p.numel() for n, p in backbone.module.named_parameters()
        if "lora_" in n and p.requires_grad)
    assert lora_params > 0, "no LoRA adapters created (regex missed the conv/ffn leaves)"

    input_ids = backbone.tokenizer(["ACGT" * 128], max_length=512)

    with torch.no_grad():
        hidden = backbone.hidden_states(backbone.module, input_ids, torch.ones_like(input_ids))

    assert tuple(hidden.shape) == (1, 512, 512)


def test_backbone_for_alias_dispatches_gpn(monkeypatch) -> None:
    from reporter.models import GPNBackbone, backbone_for_alias

    _stub_yaml("gpn-stub", "gpn", monkeypatch)
    assert backbone_for_alias("gpn-stub") is GPNBackbone


def test_backbone_for_alias_dispatches_caduceus(monkeypatch) -> None:
    """ Caduceus + PlantCaduceus both route here (shared architecture, separate YAML alias) """

    from reporter.models import CaduceusBackbone, backbone_for_alias

    _stub_yaml("caduceus-stub", "caduceus", monkeypatch)
    assert backbone_for_alias("caduceus-stub") is CaduceusBackbone

    _stub_yaml("plantcaduceus-stub", "caduceus", monkeypatch)
    assert backbone_for_alias("plantcaduceus-stub") is CaduceusBackbone


def test_baseline_cnn_is_oligo_only_and_fully_trainable() -> None:
    """ The from-scratch Baseline CNN: same-length, no flank, every weight trainable """

    from reporter.models import Baseline, backbone_for_alias

    assert backbone_for_alias("from_scratch_baseline") is Baseline

    backbone = Baseline("from_scratch_baseline")

    # Oligo-only: no crop, no flank, so the head pools the whole oligo.
    assert backbone.crop_offset == 0
    assert backbone.flank_size(170) == (0, 0)
    assert backbone.embedding_dim == 128
    # 4 dilations (1,2,4,8) x 6 stacks -> receptive field 397bp, above the 249bp largest oligo.
    assert backbone.module.receptive_field == 397
    assert backbone.module.receptive_field > 249

    # Full training: nothing frozen (contrast the LoRA/adapter backbones).
    assert all(param.requires_grad for param in backbone.module.parameters())

    # Same-length: (B, L) tokens -> (B, L, model_dim) hidden states.
    input_ids = backbone.tokenizer(["ACGT" * 42 + "AC"])
    hidden_state = backbone.module(input_ids=input_ids).last_hidden_state
    assert hidden_state.shape == (1, input_ids.shape[1], 128)
