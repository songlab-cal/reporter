"""CPU checks of the Trainium adapters: each rewritten operation against a plain reference"""

from pathlib import Path

import pytest
import torch
import yaml

from reporter.hardware import select_device
from reporter.trainium import GATES, NO_ADAPTER, SUPPORT, session, supported

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "backbones"


def test_every_supported_model_has_a_config_with_the_same_precision():
    for alias, record in SUPPORT.items():
        block = yaml.safe_load((CONFIGS / f"{alias}.yaml").read_text())
        assert block["precision"] == record["precision"], alias


def test_gate_records_match_the_support_table():
    assert set(GATES) <= set(SUPPORT)

    for alias, record in GATES.items():
        assert SUPPORT[alias]["status"] == "gated" and record["precision"] == SUPPORT[alias]["precision"]
        assert record["resume_matched"] and record["tiny_set_loss_first_min"][1] < record["tiny_set_loss_first_min"][0]


def test_neuron_is_a_device_and_unsupported_models_are_named():
    assert select_device("neuron") == "neuron"

    # Every backbone in configs/ is either supported or named as unported
    assert {path.stem for path in CONFIGS.glob("*.yaml")} == set(SUPPORT) | set(NO_ADAPTER)
    assert not set(SUPPORT) & set(NO_ADAPTER)

    for alias in NO_ADAPTER:
        with pytest.raises(ValueError, match="no Trainium adapter"):
            supported(alias)

    with pytest.raises(ValueError, match="no Trainium adapter"):
        supported("not_a_model")


def test_session_needs_the_native_stack():
    pytest.importorskip("torch")

    try:
        import torch_neuronx  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="native TorchNeuron"), session("phylogpn"):
            pass


def test_cnn_head_matmul_form_equals_the_convolution():
    from reporter.models import CNNHead
    from reporter.trainium.head import _forward_matmul

    torch.manual_seed(0)
    oligo_length, input_dim = 12, 6
    head = CNNHead(input_dim=input_dim, output_dim=3, kernel_size=oligo_length, hidden_dim=8).double()
    hidden = torch.randn(4, 20, input_dim, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(4, 20, dtype=torch.long)
    mask[:, 5:5 + oligo_length] = 1

    expected = head(hidden, mask)
    actual = _forward_matmul(head, hidden, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    expected_gradient, = torch.autograd.grad(expected.sum(), hidden)
    actual_gradient, = torch.autograd.grad(actual.sum(), hidden)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-10, atol=1e-10)


def _loop_recurrence(decay, data):
    state = torch.zeros_like(data[:, 0])
    state_list = []

    for position in range(data.shape[1]):
        state = decay[:, position] * state + data[:, position]
        state_list.append(state)

    return torch.stack(state_list, dim=1)


def test_linear_recurrence_matches_a_loop_in_value_and_gradient():
    from reporter.trainium.gamba.mamba_scan import LinearRecurrence

    torch.manual_seed(0)
    decay = torch.rand(5, 17, dtype=torch.float64, requires_grad=True)
    data = torch.randn(5, 17, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(5, 17, dtype=torch.float64)

    expected = _loop_recurrence(decay, data)
    actual = LinearRecurrence.apply(decay, data)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    expected_gradients = torch.autograd.grad((expected * weight).sum(), (decay, data))
    actual_gradients = torch.autograd.grad((actual * weight).sum(), (decay, data))

    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-10, atol=1e-10)


def test_selective_scan_matches_the_mamba_recurrence():
    from reporter.trainium.gamba.mamba_scan import selective_scan

    torch.manual_seed(0)
    batch, channels, states, length = 2, 3, 4, 11
    x = torch.randn(batch, channels, length)
    dt = torch.rand(batch, channels, length)
    A = -torch.rand(channels, states)
    B = torch.randn(batch, states, length)
    C = torch.randn(batch, states, length)
    D = torch.randn(channels)

    state = torch.zeros(batch, channels, states)
    output_list = []

    for position in range(length):
        state = torch.exp(dt[:, :, position, None] * A) * state + (dt * x)[:, :, position, None] * B[:, None, :, position]
        output_list.append((state * C[:, None, :, position]).sum(-1) + x[:, :, position] * D)

    torch.testing.assert_close(selective_scan(x, dt, A, B, C, D), torch.stack(output_list, dim=-1), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("chunk_size", [4, 8, 16])
def test_mamba2_ssd_matches_the_sequential_recurrence(chunk_size):
    from reporter.trainium.caduceus.ops import _ssd

    torch.manual_seed(0)
    batch, length, heads, head_dim, states = 2, 16, 3, 5, 4
    x = torch.randn(batch, length, heads, head_dim)
    dt = torch.rand(batch, length, heads)
    A = -torch.rand(heads)
    B = torch.randn(batch, length, 1, states)
    C = torch.randn(batch, length, 1, states)
    D = torch.randn(heads)

    state = torch.zeros(batch, heads, head_dim, states)
    output_list = []

    for position in range(length):
        decay = torch.exp(dt[:, position] * A)[:, :, None, None]
        update = (x[:, position] * dt[:, position, :, None])[..., None] * B[:, position, 0][:, None, None, :]
        state = decay * state + update
        output_list.append((state * C[:, position, 0][:, None, None, :]).sum(-1) + x[:, position] * D[None, :, None])

    torch.testing.assert_close(_ssd(x, dt, A, B, C, D, chunk_size), torch.stack(output_list, dim=1), rtol=1e-4, atol=1e-4)


def test_stable_gelu_matches_torch_in_value_and_gradient():
    from reporter.trainium.evo2.arc.special import gelu

    x = torch.linspace(-12, 12, 4001, requires_grad=True)
    expected = torch.nn.functional.gelu(x)
    actual = gelu(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    expected_gradient, = torch.autograd.grad(expected.sum(), x)
    actual_gradient, = torch.autograd.grad(actual.sum(), x)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-6)


def test_static_experts_ignores_unrouted_experts():
    from reporter.trainium.gamba.static_experts import static_experts

    torch.manual_seed(0)

    class Experts:
        num_experts = 4
        gate_up_proj = torch.randn(4, 12, 5)
        down_proj = torch.randn(4, 5, 6)
        act_fn = staticmethod(torch.nn.functional.silu)

    hidden = torch.randn(7, 5)
    index = torch.randint(0, 4, (7, 2))
    weights = torch.rand(7, 2)
    expected = torch.zeros_like(hidden)

    for token in range(7):
        for slot in range(2):
            expert = int(index[token, slot])
            gate, up = (hidden[token] @ Experts.gate_up_proj[expert].T).chunk(2)
            expected[token] += weights[token, slot] * ((torch.nn.functional.silu(gate) * up) @ Experts.down_proj[expert].T)

    torch.testing.assert_close(static_experts(Experts, hidden, index, weights), expected, rtol=1e-4, atol=1e-5)


def test_fp8_is_pinned_to_the_revision_the_model_was_trained_with():
    """ The FP8 emulation must follow the checkpoint, never the alias, since this
    repository's `evo2_7b` is the 7B with no FP8 and `evo2_7b_base` is the one with it """

    source = (Path(__file__).resolve().parents[1] / "reporter" / "trainium" / "evo2" / "backbone.py").read_text()

    for alias, model_name, expected in [("evo2_7b", "evo2_7b", False), ("evo2_7b_base", "evo2_7b_base", True),
            ("evo2_1b", "evo2_1b_base", True)]:
        block = yaml.safe_load((CONFIGS / f"{alias}.yaml").read_text())
        assert block["model_name"] == model_name
        assert (block["revision"] in source) is True
        assert (f"'{model_name}': '{block['revision']}'" in source) == expected


def test_fp8_rounding_is_exact_at_grid_points_ties_and_limits():
    from reporter.trainium.evo2 import fp8

    fp8.verify("cpu")

    for kind, (bits, low, high, largest) in fp8.FORMATS.items():
        one = torch.tensor([1.0, 1.0 + 2.0 ** -bits])
        tie = (one[0] + one[1]) / 2
        # Ties go to the even mantissa, which is 1.0 here; overflow saturates
        assert fp8.fp8_round(tie.reshape(1), kind).item() == 1.0
        assert fp8.fp8_round(torch.tensor([largest * 3, -largest * 3]), kind).tolist() == [largest, -largest]


def test_fp8_layer_state_round_trips_and_the_rounded_product_is_used():
    from reporter.trainium.evo2 import fp8

    torch.manual_seed(0)
    layer = fp8.FP8Linear(64, 32, bias=False)
    state = {"scale_fwd": torch.tensor([3.0, 900.0, 1.0]), "amax_history_fwd": torch.rand(16, 3),
        "scale_bwd": torch.tensor([7e4, 1.0]), "amax_history_bwd": torch.rand(16, 2)}
    layer.set_extra_state(state)
    assert all(torch.equal(layer.get_extra_state()[k], v) for k, v in state.items())

    x = torch.randn(5, 64)
    with torch.no_grad():
        expected = torch.nn.functional.linear(fp8.quantize(x, 3.0, "e4m3"), fp8.quantize(layer.weight, 900.0, "e4m3"))
        assert torch.equal(layer(x), expected.to(layer.weight.dtype))


def test_hopper_accumulation_with_many_bits_is_the_exact_product():
    from reporter.trainium.evo2 import fp8

    torch.manual_seed(0)
    x8, w8 = fp8.fp8_round(torch.randn(3, 96) * 20).double(), fp8.fp8_round(torch.randn(7, 96) * 20).double()
    exact = (x8 @ w8.t()).float().double()
    assert torch.allclose(fp8.hopper_product(x8, w8, bits=40), exact, rtol=1e-6)
    assert not torch.equal(fp8.hopper_product(x8, w8, bits=6), exact)


def test_window_mean_equals_average_pooling():
    from reporter.trainium.common.pooling import WindowMean, install

    x = torch.randn(2, 3, 37, requires_grad=True)
    pool = torch.nn.AvgPool1d(2, 2)
    assert torch.allclose(WindowMean(2)(x), pool(x))
    model = torch.nn.Sequential(torch.nn.AvgPool1d(2, 2), torch.nn.AvgPool1d(3, 2))
    assert install(model) == 1 and type(model[1]) is torch.nn.AvgPool1d


def test_nf4_records_name_their_backbone_family():
    for alias, record in SUPPORT.items():
        if record["family"] == "nf4":
            assert record["backbone_family"] in ("carbon", "hf-transformers", "cnn", "specieslm"), alias
            assert record.get("nf4_storage", "dense") in ("dense", "codes"), alias


def test_coded_nf4_layer_equals_the_dense_one():
    bnb = pytest.importorskip("bitsandbytes")
    from reporter.trainium.nf4 import CodedNF4Linear, DenseNF4Linear

    torch.manual_seed(0)
    base = torch.nn.Linear(256, 96)
    source = bnb.nn.Linear4bit(256, 96, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
    source.load_state_dict(base.state_dict())
    source.weight = bnb.nn.Params4bit(base.weight.data.clone(), requires_grad=False, quant_type="nf4",
        compress_statistics=True)._quantize("cpu")
    dense, coded = DenseNF4Linear(source), CodedNF4Linear(source)
    x = torch.randn(4, 256, requires_grad=True)
    yd, yc = dense(x), coded(x)
    assert torch.equal(coded.expand(), dense.weight) and torch.equal(yd, yc)
    assert torch.equal(torch.autograd.grad(yd.sum(), x)[0], torch.autograd.grad(yc.sum(), x)[0])


def test_host_dropout_leaves_the_host_alone():
    from reporter.trainium.common import host_dropout

    x = torch.ones(1000)
    torch.manual_seed(3)
    expected = torch.nn.functional.dropout(x, 0.3, True)

    with host_dropout.functional():
        torch.manual_seed(3)
        assert torch.equal(torch.nn.functional.dropout(x, 0.3, True), expected)

    assert torch.nn.functional.dropout is not None
