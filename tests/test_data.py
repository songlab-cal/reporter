from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402

from reporter.data import (  # noqa: E402
    DistributedWeightedSampler,
    MPRADataset,
    make_sampler,
)
from reporter.losses import get_weighted_loss  # noqa: E402
from tests.data_fixtures import write_partition


def _write_synthetic_parquet(
    dirpath: Path,
    study: str,
    split: str,
    n: int,
    rng: np.random.Generator,
    *,
    weight_dist: str = "gamma",
) -> Path:
    """Write a single split parquet at the path the dataset expects."""
    if weight_dist == "gamma":
        w = rng.gamma(shape=2.0, scale=1.0, size=n) + 0.01
    elif weight_dist == "uniform":
        w = np.ones(n)
    else:
        raise ValueError(weight_dist)
    table = pa.table(
        {
            "x": rng.normal(size=n).astype(np.float32),
            "y": rng.normal(size=n).astype(np.float32),
            "weight": w.astype(np.float64),
        }
    )
    return write_partition(table, dirpath.parent, study, split)


@pytest.fixture
def config(tmp_path: Path) -> dict:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    return {"paths": {"dataset_bundle": str(split_dir)}, "training_set": "full"}


@pytest.fixture
def synthetic_dataset(config: dict) -> MPRADataset:
    rng = np.random.default_rng(0)
    split_dir = Path(config["paths"]["dataset_bundle"])
    _write_synthetic_parquet(split_dir, "toy", "training", n=200, rng=rng)
    return MPRADataset(
        "toy", "training", feature_columns=["x"], label_column="y", config=config
    )


def test_dataset_basic(synthetic_dataset: MPRADataset) -> None:
    ds = synthetic_dataset
    assert len(ds) == 200
    assert ds.weights.shape == (200,)
    assert ds.weights.dtype == torch.float64
    assert (ds.weights > 0).all().item()
    # Normalized to mean = 1.
    assert np.isclose(ds.weights.mean().item(), 1.0)
    assert ds.weight_scale > 0
    item = ds[0]
    assert set(item) == {"x", "y", "weight"}
    assert isinstance(item["weight"], float)


def test_weights_are_scale_invariant(tmp_path: Path, config: dict) -> None:
    """Multiplying the parquet weight column by any positive constant must
    yield the same normalized `self.weights` (up to float noise)."""
    rng = np.random.default_rng(123)
    split_dir = Path(config["paths"]["dataset_bundle"])
    n = 50
    w = rng.gamma(shape=2.0, scale=1.0, size=n) + 0.01
    x = rng.normal(size=n).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)

    for study, scale in [("raw", 1.0), ("big", 1e6), ("tiny", 1e-6)]:
        write_partition(
            pa.table({"x": x, "y": y, "weight": (w * scale).astype(np.float64)}),
            split_dir.parent, study,
        )

    ds_raw = MPRADataset(
        "raw", "training", feature_columns=["x"], label_column="y", config=config
    )
    ds_big = MPRADataset(
        "big", "training", feature_columns=["x"], label_column="y", config=config
    )
    ds_tiny = MPRADataset(
        "tiny", "training", feature_columns=["x"], label_column="y", config=config
    )
    assert torch.allclose(ds_raw.weights, ds_big.weights, atol=1e-9)
    assert torch.allclose(ds_raw.weights, ds_tiny.weights, atol=1e-9)
    # weight_scale tracks the raw magnitude.
    assert ds_big.weight_scale > ds_raw.weight_scale > ds_tiny.weight_scale


def test_dataset_rejects_nonpositive_weights(tmp_path: Path, config: dict) -> None:
    split_dir = Path(config["paths"]["dataset_bundle"])
    write_partition(
        pa.table({"x": [1.0, 2.0], "y": [0.0, 0.0], "weight": [1.0, 0.0]}),
        split_dir.parent, "bad",
    )
    with pytest.raises(ValueError, match="strictly positive"):
        MPRADataset(
            "bad", "training", feature_columns=["x"], label_column="y", config=config
        )


def test_weight_from_count_columns(tmp_path: Path, config: dict) -> None:
    """``weight_column=None`` + ``count_columns=[...]`` uses the row sum as the weight.

    This is the path the MPRA studies take -- their split parquets ship count
    columns but no committed ``weight`` column.
    """

    rng = np.random.default_rng(99)
    split_dir = Path(config["paths"]["dataset_bundle"])
    n = 64
    dna = rng.integers(1, 100, size=n).astype(np.float64)
    rna = rng.integers(0, 5000, size=n).astype(np.float64)
    seq = np.array(["ACGT" * 4] * n)

    write_partition(
        pa.table({"seq": seq, "k562_dna": dna, "k562_rna": rna}),
        split_dir.parent, "mpra_like",
    )

    ds = MPRADataset(
        "mpra_like",
        "training",
        feature_columns=["seq", "k562_dna", "k562_rna"],
        label_column=None,
        weight_column=None,
        count_columns=["k562_dna", "k562_rna"],
        config=config,
    )

    assert len(ds) == n
    # Weight per row should be proportional to (dna + rna), normalized to mean 1.
    raw = dna + rna
    expected = raw / raw.mean()
    np.testing.assert_allclose(ds.weights.numpy(), expected, atol=1e-9)
    item = ds[0]
    assert set(item) == {"seq", "k562_dna", "k562_rna", "weight"}
    assert "y" not in item


def test_weight_from_count_columns_rejects_missing_inputs(tmp_path: Path, config: dict) -> None:
    """No weight column AND no count_columns -> ValueError."""

    split_dir = Path(config["paths"]["dataset_bundle"])
    write_partition(
        pa.table({"x": [1.0, 2.0], "y": [0.0, 0.0]}),
        split_dir.parent, "nothing",
    )

    with pytest.raises(ValueError, match="count_columns"):
        MPRADataset(
            "nothing",
            "training",
            feature_columns=["x"],
            label_column=None,
            weight_column=None,
            config=config,
        )


def test_sampling_frequency_matches_weights(
    synthetic_dataset: MPRADataset,
) -> None:
    """Empirical pick frequency converges to w_i / sumw."""
    ds = synthetic_dataset
    torch.manual_seed(0)
    sampler = WeightedRandomSampler(ds.weights, num_samples=200_000, replacement=True)
    draws = list(sampler)
    counts = np.bincount(draws, minlength=len(ds)).astype(np.float64)
    emp = counts / counts.sum()
    expected = (ds.weights / ds.weights.sum()).numpy()
    # Total-variation distance; bounded by Monte Carlo noise ~ O(1/sqrt(M)).
    tv = 0.5 * np.abs(emp - expected).sum()
    assert tv < 0.02, f"TV distance {tv:.4f} too large"


def test_weighted_loss_is_unbiased() -> None:
    """Average L_hat over many minibatches recovers the uniform-mean loss.

    Weights are pre-normalized to mean 1 (as the dataset does on init), so
    `get_weighted_loss(l, w) = mean(l/w)` is the unbiased estimator.
    """
    rng = np.random.default_rng(1)
    n = 200
    losses_np = rng.uniform(0.0, 5.0, size=n)
    w_raw = rng.gamma(shape=2.0, scale=1.0, size=n) + 0.01
    w_np = w_raw / w_raw.mean()  # mirror dataset normalization
    losses = torch.tensor(losses_np, dtype=torch.double)
    w = torch.tensor(w_np, dtype=torch.double)
    target = float(losses.mean())  # uniform-mean loss L

    torch.manual_seed(42)
    sampler = WeightedRandomSampler(w, num_samples=80_000, replacement=True)
    indices = list(sampler)
    batch_size = 16
    estimates = []
    for start in range(0, len(indices) - batch_size + 1, batch_size):
        b = indices[start : start + batch_size]
        estimates.append(get_weighted_loss(losses[b], w[b]).item())
    mean_est = float(np.mean(estimates))
    se = float(np.std(estimates) / np.sqrt(len(estimates)))
    # Within 4 SE -- generous for stability, still catches systematic bias.
    assert abs(mean_est - target) < 4 * se, (
        f"mean estimate {mean_est:.4f} vs target {target:.4f} (SE {se:.4f})"
    )


def test_weighted_loss_scale_invariant_in_w() -> None:
    """Rescaling weights by any positive constant must not change the result
    (because the dataset's pre-normalization would already cancel it). We test
    by passing the same w twice at different scales -- the *value* is preserved
    up to floating-point noise."""
    rng = np.random.default_rng(7)
    losses = torch.tensor(rng.uniform(0.0, 5.0, size=64), dtype=torch.double)
    w = torch.tensor(rng.gamma(2.0, 1.0, size=64) + 0.01, dtype=torch.double)
    w_norm = w / w.mean()
    a = get_weighted_loss(losses, w_norm).item()
    b = get_weighted_loss(losses, (w * 1e3) / (w * 1e3).mean()).item()
    assert abs(a - b) < 1e-10


def test_distributed_sampler_equivalence() -> None:
    """Union of W independent per-rank streams matches a single-rank stream."""
    rng = np.random.default_rng(2)
    w = torch.tensor(
        rng.gamma(shape=2.0, scale=1.0, size=50) + 0.01, dtype=torch.double
    )
    expected = (w / w.sum()).numpy()

    world = 4
    per_rank = 20_000
    pooled = Counter()
    for r in range(world):
        s = DistributedWeightedSampler(
            w, num_samples=per_rank * world, num_replicas=world, rank=r, seed=7
        )
        s.set_epoch(0)
        pooled.update(list(s))

    counts = np.array([pooled[i] for i in range(len(w))], dtype=np.float64)
    emp = counts / counts.sum()
    tv = 0.5 * np.abs(emp - expected).sum()
    assert tv < 0.02, f"pooled TV {tv:.4f} too large"


def test_distributed_sampler_rank_streams_differ() -> None:
    """Distinct ranks at the same epoch must produce different index sequences."""
    w = torch.ones(40, dtype=torch.double)
    a = list(
        DistributedWeightedSampler(
            w, num_samples=400, num_replicas=4, rank=0, seed=11
        )
    )
    b = list(
        DistributedWeightedSampler(
            w, num_samples=400, num_replicas=4, rank=1, seed=11
        )
    )
    assert a != b


def test_distributed_sampler_reproducible_per_epoch() -> None:
    """Same (seed, epoch, rank) -> same stream; bumping epoch changes it."""
    w = torch.ones(40, dtype=torch.double)
    s1 = DistributedWeightedSampler(w, num_samples=400, num_replicas=2, rank=0, seed=3)
    s1.set_epoch(5)
    s2 = DistributedWeightedSampler(w, num_samples=400, num_replicas=2, rank=0, seed=3)
    s2.set_epoch(5)
    s3 = DistributedWeightedSampler(w, num_samples=400, num_replicas=2, rank=0, seed=3)
    s3.set_epoch(6)
    assert list(s1) == list(s2)
    assert list(s1) != list(s3)


def test_make_sampler_dispatch(synthetic_dataset: MPRADataset) -> None:
    single = make_sampler(synthetic_dataset, distributed=False, seed=0)
    assert isinstance(single, WeightedRandomSampler)
    dist = make_sampler(synthetic_dataset, distributed=True, seed=0)
    assert isinstance(dist, DistributedWeightedSampler)
    assert dist.num_replicas == 1  # no process group -> single "rank"


def test_end_to_end_gradient_matches_uniform_reference(
    synthetic_dataset: MPRADataset,
) -> None:
    """Accumulated gradient under (sample-by-w + 1/w loss) matches the
    uniform-sampled, unweighted reference in expectation."""
    ds = synthetic_dataset
    n = len(ds)

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        return {
            "x": torch.tensor([b["x"] for b in batch], dtype=torch.float32),
            "y": torch.tensor([b["y"] for b in batch], dtype=torch.float32),
            "w": torch.tensor([b["weight"] for b in batch], dtype=torch.float64),
        }

    torch.manual_seed(0)
    model_is = torch.nn.Linear(1, 1)
    model_ref = torch.nn.Linear(1, 1)
    model_ref.load_state_dict(model_is.state_dict())

    # Reference: uniform sampling, unweighted mean loss over the full dataset.
    x_all = torch.tensor([ds[i]["x"] for i in range(n)], dtype=torch.float32).view(-1, 1)
    y_all = torch.tensor([ds[i]["y"] for i in range(n)], dtype=torch.float32)
    pred_ref = model_ref(x_all).squeeze(-1)
    ref_loss = torch.nn.functional.mse_loss(pred_ref, y_all, reduction="mean")
    ref_loss.backward()
    ref_grad_w = model_ref.weight.grad.detach().clone()
    ref_grad_b = model_ref.bias.grad.detach().clone()

    # IS estimator: average gradients over many large minibatches.
    torch.manual_seed(0)
    sampler = WeightedRandomSampler(ds.weights, num_samples=20_000, replacement=True)
    data_loader = DataLoader(ds, batch_size=128, sampler=sampler, collate_fn=collate)
    acc_w = torch.zeros_like(model_is.weight)
    acc_b = torch.zeros_like(model_is.bias)
    num_batches = 0
    for batch in data_loader:
        model_is.zero_grad()
        pred = model_is(batch["x"].unsqueeze(-1)).squeeze(-1)
        per_ex = (pred - batch["y"]) ** 2
        loss = get_weighted_loss(per_ex.double(), batch["w"])
        loss.backward()
        acc_w += model_is.weight.grad.detach()
        acc_b += model_is.bias.grad.detach()
        num_batches += 1
    is_grad_w = acc_w / num_batches
    is_grad_b = acc_b / num_batches

    # Cosine similarity on the flattened gradient.
    g_ref = torch.cat([ref_grad_w.flatten(), ref_grad_b.flatten()])
    g_is = torch.cat([is_grad_w.flatten(), is_grad_b.flatten()])
    cos = torch.nn.functional.cosine_similarity(g_ref, g_is, dim=0).item()
    assert cos > 0.95, f"cosine {cos:.4f} too low -- gradient direction mismatch"
