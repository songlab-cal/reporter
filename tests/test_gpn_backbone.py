"""Exercise real local GPN ByteNet checkpoints, token IDs and LoRA gradients."""
import torch
import pytest

from reporter.config import use_config
from reporter.models import LoRAConfig
from reporter.models.gpn import GPNBackbone, load_gpn_tokenizer


@pytest.fixture
def local_gpn(tmp_path):
    pytest.importorskip("gpn.model", reason="Install REPORTER's optional gpn dependencies")
    from gpn.model import GPNConfig, GPNForMaskedLM
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(42)
    config = GPNConfig(encoder="bytenet", embedding="embedding", hidden_size=16,
                       num_hidden_layers=3, first_kernel_size=9, rest_kernel_size=5,
                       slim=False, mlm_head_transform=False, bias=False)
    model = GPNForMaskedLM(config).eval()
    model.save_pretrained(tmp_path)
    tokenizer = Tokenizer(models.BPE(vocab={"[PAD]": 0, "[MASK]": 1, "[UNK]": 2,
                                           "a": 3, "c": 4, "g": 5, "t": 6},
                                     merges=[], unk_token="[UNK]", fuse_unk=False))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]",
                           mask_token="[MASK]", unk_token="[UNK]").save_pretrained(tmp_path)
    block = dict(family="gpn", huggingface_id=str(tmp_path), tokenizer_id=str(tmp_path),
                 context_size=64, pad_to_multiple_of=1)
    return model, block


def test_local_tokenizer_keeps_unknown_bases_and_padding_distinct(local_gpn):
    _, block = local_gpn
    tokenize = load_gpn_tokenizer(block)
    actual = tokenize(["ACGTNN", "acgt"])
    assert actual.tolist() == [[3, 4, 5, 6, 2, 2], [3, 4, 5, 6, 0, 0]]
    assert tokenize.pad_token_idx == 0


def test_bytenet_parity_adaptation_and_reload(local_gpn):
    reference, block = local_gpn
    with use_config({"backbones": {"local": block}}):
        backbone = GPNBackbone("local", dtype=torch.float32)
    backbone.module.eval()
    tokens = backbone.tokenizer(["ACGTN" * 6])
    mask = torch.ones_like(tokens)
    with torch.no_grad():
        expected = reference.model(input_ids=tokens).last_hidden_state
        actual = backbone.hidden_states(backbone.module, tokens, mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (1, 30, 16)
    assert backbone.flank_size(59) == (2, 3)
    backbone.apply_lora(LoRAConfig(adapter_size=4, alpha=4,
        target_modules=r"encoder\.layer\.\d+\.layer\.(2|6|10)"))
    with torch.no_grad():
        torch.testing.assert_close(backbone.hidden_states(backbone.module, tokens, mask), expected,
                                   rtol=0, atol=0)
    before = {name: p.detach().clone() for name, p in backbone.module.named_parameters()
              if not p.requires_grad}
    parameters = [p for p in backbone.module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    output = backbone.hidden_states(backbone.module, tokens, mask)
    (output * torch.randn_like(output)).mean().backward()
    grads = {n: p.grad for n, p in backbone.module.named_parameters() if p.requires_grad}
    assert len(grads) == 18
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert all(torch.count_nonzero(g) for n, g in grads.items() if "lora_B" in n)
    optimizer.step()
    assert all(torch.equal(p, before[n]) for n, p in backbone.module.named_parameters() if n in before)
    with torch.no_grad():
        after = backbone.hidden_states(backbone.module, tokens, mask)
    assert not torch.equal(after, expected)
    saved = {n: p.detach().clone() for n, p in backbone.module.state_dict().items()}
    with torch.no_grad():
        parameters[0].add_(1)
    backbone.module.load_state_dict(saved, strict=True)
    with torch.no_grad():
        torch.testing.assert_close(backbone.hidden_states(backbone.module, tokens, mask), after,
                                   rtol=0, atol=0)


def test_asset_change_is_rejected(local_gpn):
    _, block = local_gpn
    block["model_assets_sha256"] = {"config.json": "0" * 64}
    with use_config({"backbones": {"local": block}}), pytest.raises(ValueError, match="asset changed"):
        GPNBackbone("local")


def test_incomplete_checkpoint_is_rejected(local_gpn):
    from safetensors.torch import load_file, save_file
    from pathlib import Path

    _, block = local_gpn
    path = Path(block["huggingface_id"]) / "model.safetensors"
    state = load_file(path)
    state.pop("model.encoder.layer.0.layer.2.weight")
    save_file(state, path, metadata={"format": "pt"})
    with use_config({"backbones": {"local": block}}), pytest.raises(ValueError, match="does not match"):
        GPNBackbone("local")
