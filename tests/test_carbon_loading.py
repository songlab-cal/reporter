"""Carbon checkpoint provenance and single-GPU placement without downloading weights."""

from types import SimpleNamespace

import peft
import pytest
import torch
import transformers

from reporter.models import carbon


@pytest.mark.parametrize("quantize", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_carbon_loads_model_and_tokenizer_at_the_pinned_revision(monkeypatch, quantize, fallback):
    block = {
        "huggingface_id": "fixture/carbon",
        "revision": "a" * 40,
        "context_size": 2046,
    }
    monkeypatch.setattr(carbon, "resolve_backbone", lambda alias: block)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    module = torch.nn.Linear(4, 4)
    module.config = SimpleNamespace(hidden_size=4)
    model_calls, tokenizer_calls = [], []

    def load_model(model_id, **kwargs):
        model_calls.append((model_id, kwargs))
        if fallback:
            raise ValueError("Only a causal-LM class is registered")
        return module

    def load_causal_model(model_id, **kwargs):
        model_calls.append((model_id, kwargs))
        return SimpleNamespace(base_model=module)

    def load_tokenizer(model_id, **kwargs):
        tokenizer_calls.append((model_id, kwargs))
        return SimpleNamespace(pad_token_id=0)

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load_model)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load_causal_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(peft, "prepare_model_for_kbit_training", lambda model, **kwargs: model)

    backbone = carbon.CarbonBackbone("fixture", quantize=quantize)
    assert backbone.module is module
    assert len(model_calls) == (2 if fallback else 1)
    assert len(tokenizer_calls) == 1
    for model_id, kwargs in model_calls + tokenizer_calls:
        assert model_id == block["huggingface_id"]
        assert kwargs["revision"] == block["revision"]
    for _, kwargs in model_calls:
        if quantize:
            assert kwargs["device_map"] == {"": 0}
            assert kwargs["quantization_config"].load_in_4bit
        else:
            assert "device_map" not in kwargs
    assert sum(backbone.flank_size(200)) + 200 == 2046
