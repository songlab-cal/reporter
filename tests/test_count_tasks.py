"""Boundary observations and missingness in paired-count training/evaluation."""

import pytest
import torch

from reporter.training.tasks import CountTask


@pytest.mark.parametrize('training', [False, True])
def test_count_task_boundaries_aggregation_and_importance_weights(training) -> None:
    x = torch.tensor([[0., 2.], [3., float('nan')], [0., 0.]], dtype=torch.float64)
    y = torch.tensor([[4., 0.], [1., 7.], [0., 0.]], dtype=torch.float64)
    theta = torch.zeros_like(x, requires_grad=True)
    weights = torch.tensor([0.5, 2., 1.], dtype=torch.float64)
    result = CountTask().compute(
        theta, input_count=x, output_count=y, weights=weights, training=training,
    )
    ln2 = torch.tensor(2., dtype=torch.float64).log()
    ln3 = torch.tensor(3., dtype=torch.float64).log()
    row2 = 3 * ln3 - 4 * ln2
    inv_w = weights.reciprocal() if training else torch.ones_like(weights)
    expected_losses = torch.stack([4 * ln2 * inv_w[0] + row2 * inv_w[1], 2 * ln2 * inv_w[0]])
    expected_counts = torch.stack([4 * inv_w[0] + 4 * inv_w[1], 2 * inv_w[0]])
    expected_valid = torch.stack([inv_w[0] + inv_w[1], inv_w[0]])
    torch.testing.assert_close(result['per_cell_loss_sum'], expected_losses)
    torch.testing.assert_close(result['per_cell_count_sum'], expected_counts)
    torch.testing.assert_close(result['per_cell_valid_sum'], expected_valid)
    torch.testing.assert_close(result['loss'], (3 * ln2 * inv_w[0] + row2 * inv_w[1]) / 3)
    assert result['log_rate'] is theta
    result['loss'].backward()
    expected_grad = torch.tensor([[-1., 0.5], [1., 0.], [0., 0.]], dtype=torch.float64)
    expected_grad *= inv_w[:, None] / 3
    torch.testing.assert_close(theta.grad, expected_grad)


def test_count_task_excludes_invalid_pairs_before_loss_and_backward() -> None:
    x = torch.tensor([[float('nan'), 1., float('inf'), 1., -1., 1., 0.]])
    y = torch.tensor([[1., float('nan'), 1., float('inf'), 2., -1., 0.]])
    theta = torch.full_like(x, float('nan'), requires_grad=True)
    result = CountTask().compute(theta, input_count=x, output_count=y)
    assert result['loss'].item() == 0
    for key in ('per_cell_loss_sum', 'per_cell_valid_sum', 'per_cell_count_sum'):
        torch.testing.assert_close(result[key], torch.zeros(x.shape[1]))
    result['loss'].backward()
    torch.testing.assert_close(theta.grad, torch.zeros_like(theta))


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_count_task_large_depth_with_low_precision_head(dtype) -> None:
    x = torch.tensor([[0., 100000.]])
    y = torch.tensor([[100000., 200000.]])
    theta = torch.zeros_like(x, dtype=dtype, requires_grad=True)
    result = CountTask().compute(theta, input_count=x, output_count=y)
    assert torch.isfinite(result['loss'])
    torch.testing.assert_close(result['per_cell_count_sum'], torch.tensor([100000., 300000.]))
    torch.testing.assert_close(result['per_cell_valid_sum'], torch.ones(2))
    result['loss'].backward()
    assert torch.isfinite(theta.grad).all()
