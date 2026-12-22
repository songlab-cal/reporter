from __future__ import annotations

import pytest
import torch

from reporter.losses import binomial_loss, multinomial_loss, negative_binomial_loss


def test_binomial_matches_distribution_excess_nll() -> None:
    x = torch.tensor([1., 7., 23., 100.], dtype=torch.float64)
    y = torch.tensor([9., 3., 17., 2.], dtype=torch.float64)
    theta = torch.tensor([-2., 0., 1., 4.], dtype=torch.float64, requires_grad=True)
    n = x + y
    nll = -torch.distributions.Binomial(n, logits=theta).log_prob(y)
    saturated = -torch.distributions.Binomial(n, probs=y / n).log_prob(y)
    actual = binomial_loss(x, y, theta)
    torch.testing.assert_close(actual, nll - saturated)
    grad = torch.autograd.grad(actual.sum(), theta)[0]
    torch.testing.assert_close(grad, n * theta.sigmoid() - y)


def test_binomial_preserves_legacy_loss_and_gradients_with_pseudocounts() -> None:
    x = torch.tensor([0.1, 1., 3.5, 25., 1000.], dtype=torch.float64)
    y = torch.tensor([4.2, 0., 0.25, 200., 2.], dtype=torch.float64)
    theta = torch.tensor([-5., 0., 2., -1., 5.], dtype=torch.float64, requires_grad=True)
    new = binomial_loss(x, y, theta)
    old = negative_binomial_loss(x, y, x.log() + theta)
    torch.testing.assert_close(new, old, atol=1e-10, rtol=1e-10)
    new_grad = torch.autograd.grad(new.sum(), theta, retain_graph=True)[0]
    old_grad = torch.autograd.grad(old.sum(), theta)[0]
    torch.testing.assert_close(new_grad, old_grad, atol=1e-10, rtol=1e-10)


def test_binomial_zero_counts_and_extreme_logits() -> None:
    x = torch.tensor([0., 10., 0., 0., 10.], dtype=torch.float64)
    y = torch.tensor([10., 0., 0., 10., 0.], dtype=torch.float64)
    theta = torch.tensor([0., 0., 1000., -1000., 1000.], dtype=torch.float64, requires_grad=True)
    loss = binomial_loss(x, y, theta)
    ln2 = torch.tensor(2., dtype=torch.float64).log()
    expected = torch.tensor([0., 0., 0., 10000., 10000.], dtype=torch.float64)
    expected[:2] = 10 * ln2
    torch.testing.assert_close(loss, expected)
    loss.sum().backward()
    torch.testing.assert_close(theta.grad, torch.tensor([-5., 5., 0., -10., 10.], dtype=torch.float64))


def test_binomial_zero_at_saturation_including_boundaries() -> None:
    x = torch.tensor([0., 10., 0., 2.], dtype=torch.float64)
    y = torch.tensor([10., 0., 0., 6.], dtype=torch.float64)
    theta = torch.tensor([float('inf'), -float('inf'), 0., 3.], dtype=torch.float64)
    theta[-1] = torch.tensor(3., dtype=torch.float64).log()
    theta.requires_grad_()
    loss = binomial_loss(x, y, theta)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-12, rtol=0)
    loss.sum().backward()
    torch.testing.assert_close(theta.grad, torch.zeros_like(theta), atol=1e-12, rtol=0)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_binomial_low_precision_head_preserves_large_counts(dtype) -> None:
    x = torch.tensor([100000., 0.])
    y = torch.tensor([200000., 100000.])
    theta = torch.zeros(2, dtype=dtype, requires_grad=True)
    actual = binomial_loss(x, y, theta)
    reference = binomial_loss(x.double(), y.double(), theta.double())
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), reference, atol=0.02, rtol=1e-6)
    actual.sum().backward()
    assert torch.isfinite(theta.grad).all()


# ----------------------------------------------------------------------------
# negative_binomial_loss
# ----------------------------------------------------------------------------


def _nb_reference_shifted_loss(x: torch.Tensor, y: torch.Tensor, log_p: torch.Tensor) -> torch.Tensor:
    """Reference: torch.distributions NLL minus the saturated NLL at p = y."""
    x_f = x.to(log_p.dtype)
    y_f = y.to(log_p.dtype)
    logits = log_p - torch.log(x_f)
    nll = -torch.distributions.NegativeBinomial(total_count=x_f, logits=logits).log_prob(y_f)
    # Saturated: p = y. For y=0 we get p=0 (logits=-inf); skip that here, callers avoid it.
    logits_sat = torch.log(y_f) - torch.log(x_f)
    sat_nll = -torch.distributions.NegativeBinomial(total_count=x_f, logits=logits_sat).log_prob(y_f)
    return nll - sat_nll


def test_nb_zero_at_saturated_p() -> None:
    x = torch.tensor([5.0, 10.0, 3.0, 20.0])
    y = torch.tensor([2, 7, 1, 15])
    log_p = torch.log(y.to(torch.float64))
    loss = negative_binomial_loss(x.to(torch.float64), y, log_p)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-10, rtol=0)


def test_nb_strictly_positive_off_saturated() -> None:
    x = torch.tensor([5.0, 10.0, 3.0])
    y = torch.tensor([2, 7, 1])
    log_p = torch.log(y.float()) + 0.5  # bumped away from saturated
    loss = negative_binomial_loss(x, y, log_p)
    assert torch.all(loss > 0)


def test_nb_matches_reference() -> None:
    torch.manual_seed(0)
    x = torch.randint(1, 50, (8,)).to(torch.float64)
    y = torch.randint(1, 50, (8,))  # y > 0 so reference's log(y) is finite
    log_p = torch.randn(8, dtype=torch.float64)
    ours = negative_binomial_loss(x, y, log_p)
    ref = _nb_reference_shifted_loss(x, y, log_p)
    torch.testing.assert_close(ours, ref, atol=1e-8, rtol=1e-8)


def test_nb_parametrization_mean_equals_p() -> None:
    """E[y | x, p] = p under our parametrization."""
    x = torch.tensor(10.0, dtype=torch.float64)
    log_p = torch.tensor(2.0, dtype=torch.float64)
    dist = torch.distributions.NegativeBinomial(total_count=x, logits=log_p - torch.log(x))
    torch.testing.assert_close(dist.mean, log_p.exp())


def test_nb_handles_y_zero_without_nan() -> None:
    x = torch.tensor([5.0, 5.0])
    y = torch.tensor([0, 0])
    log_p = torch.tensor([-1.0, 2.0])
    loss = negative_binomial_loss(x, y, log_p)
    assert torch.isfinite(loss).all()
    # Analytical: when y = 0, shifted = x * log((x + p) / x) = x * log1p(p / x).
    expected = x * torch.log1p(log_p.exp() / x)
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)


def test_nb_y_zero_and_log_p_neg_inf_gives_zero() -> None:
    """Saturated case for y = 0 is p = 0 (log_p = -inf); loss should be 0."""
    x = torch.tensor([5.0])
    y = torch.tensor([0])
    log_p = torch.tensor([float("-inf")])
    loss = negative_binomial_loss(x, y, log_p)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-10, rtol=0)


def test_nb_gradient_flows_through_log_p() -> None:
    x = torch.tensor([5.0, 10.0])
    y = torch.tensor([2, 7])
    log_p = torch.tensor([0.5, 1.5], requires_grad=True)
    loss = negative_binomial_loss(x, y, log_p).sum()
    loss.backward()
    assert log_p.grad is not None
    assert torch.isfinite(log_p.grad).all()
    assert torch.all(log_p.grad.abs() > 0)


def test_nb_shape_preservation_batch_first() -> None:
    x = torch.full((4, 3), 5.0)
    y = torch.full((4, 3), 2)
    log_p = torch.zeros(4, 3)
    loss = negative_binomial_loss(x, y, log_p)
    assert loss.shape == (4, 3)


# ----------------------------------------------------------------------------
# multinomial_loss
# ----------------------------------------------------------------------------


def test_multinomial_zero_at_saturated_p() -> None:
    x = torch.tensor([[3, 5, 2], [10, 0, 0]])
    n = x.sum(dim=-1, keepdim=True).to(torch.float64)
    log_p = torch.where(x > 0, torch.log(x.to(torch.float64) / n), torch.zeros(1, dtype=torch.float64))
    loss = multinomial_loss(x, log_p)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-10, rtol=0)


def test_multinomial_strictly_positive_off_saturated() -> None:
    x = torch.tensor([[3, 5, 2], [1, 1, 8]])
    # Uniform log-probs across 3 categories.
    log_p = torch.full((2, 3), -torch.log(torch.tensor(3.0)))
    loss = multinomial_loss(x, log_p)
    assert torch.all(loss > 0)


def test_multinomial_matches_torch_distributions() -> None:
    torch.manual_seed(0)
    # Use randint(1, ...) to keep n > 0 and avoid the all-zero-row edge case
    # the reference's Multinomial(total_count=0) doesn't model cleanly.
    x = torch.randint(1, 10, (5, 4))
    log_p = torch.randn(5, 4, dtype=torch.float64).log_softmax(dim=-1)
    ours = multinomial_loss(x, log_p)

    n = x.sum(dim=-1).to(torch.float64)
    ref = []
    for i in range(x.shape[0]):
        x_i = x[i].to(torch.float64)
        # Actual NLL: use probs directly to avoid logits re-normalization.
        nll = -torch.distributions.Multinomial(
            total_count=int(n[i]), probs=log_p[i].exp()
        ).log_prob(x_i)
        # Saturated NLL (MLE: p_k = x_k / n). probs= avoids the log_softmax
        # rescaling that logits= would apply.
        p_sat = x_i / n[i]
        sat = -torch.distributions.Multinomial(
            total_count=int(n[i]), probs=p_sat
        ).log_prob(x_i)
        ref.append(nll - sat)
    torch.testing.assert_close(ours, torch.stack(ref), atol=1e-8, rtol=1e-8)


def test_multinomial_handles_zero_categories() -> None:
    """x_k == 0 contributes 0 regardless of log_p_k (even log_p_k = -inf)."""
    x = torch.tensor([[3, 0, 5]])
    log_p = torch.tensor([[-1.0, float("-inf"), -0.5]])  # -inf only where x == 0
    loss = multinomial_loss(x, log_p)
    assert torch.isfinite(loss).all()


def test_multinomial_handles_all_zero_row() -> None:
    x = torch.tensor([[0, 0, 0]])
    log_p = torch.full((1, 3), -torch.log(torch.tensor(3.0)))
    loss = multinomial_loss(x, log_p)
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-10, rtol=0)


def test_multinomial_gradient_flows_through_log_p() -> None:
    x = torch.tensor([[3, 5, 2]])
    raw = torch.randn(1, 3, requires_grad=True)
    log_p = raw.log_softmax(dim=-1)
    loss = multinomial_loss(x, log_p).sum()
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert torch.all(raw.grad.abs().sum() > 0)


def test_multinomial_shape_batch_first() -> None:
    x = torch.randint(0, 5, (7, 4))
    log_p = torch.randn(7, 4).log_softmax(dim=-1)
    loss = multinomial_loss(x, log_p)
    assert loss.shape == (7,)


def test_multinomial_higher_rank_reduces_only_last_dim() -> None:
    x = torch.randint(0, 5, (2, 3, 4))
    log_p = torch.randn(2, 3, 4).log_softmax(dim=-1)
    loss = multinomial_loss(x, log_p)
    assert loss.shape == (2, 3)
