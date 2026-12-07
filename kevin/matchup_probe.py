"""Compare matchup models using known identities and held-out unordered pairs."""
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

ROOT = Path(__file__).resolve().parent.parent


def main():
    with (ROOT / "train.csv").open() as source:
        rows = [(int(r["pokemon_id1"]), int(r["pokemon_id2"]), float(r["result"]))
                for r in csv.DictReader(source) if r["pokemon_id1"] and r["pokemon_id2"]]
    left, right, score = np.array(rows).T
    ids, indices = np.unique(np.concatenate([left, right]), return_inverse=True)
    left, right = np.split(indices, 2)
    n = len(ids)
    pair = np.minimum(left, right) * n + np.maximum(left, right)
    keys = np.unique(pair)
    rng = np.random.default_rng(3780)
    valid = np.isin(pair, rng.choice(keys, len(keys) // 5, replace=False))
    a, b, y = left[~valid], right[~valid], score[~valid]
    av, bv, target = left[valid], right[valid], score[valid]

    def report(name, predictions):
        error = target - np.clip(predictions, 0, 10)
        print(f"{name}: RMSE {np.sqrt(np.mean(error**2)):.4f}")

    print(f"{len(rows)} labeled rows, {n} identities, {len(keys)} unordered pairs, "
          f"{len(target)} validation rows")
    report("Constant 5", 5)
    i = np.arange(len(y))
    design = coo_matrix((np.r_[np.ones(len(y)), -np.ones(len(y))],
                         (np.tile(i, 2), np.r_[a, b])), shape=(len(y), n)).tocsr()
    strength = lsqr(design, y - 5, damp=1)[0]
    base = 5 + strength[av] - strength[bv]
    report("Identity strength difference", base)

    # Check whether reversing the order gives complementary scores.
    sums = np.zeros((n, n))
    counts = np.zeros((n, n), dtype=int)
    np.add.at(sums, (a, b), y)
    np.add.at(counts, (a, b), 1)
    means = sums / np.maximum(counts, 1)
    both = np.triu((counts > 0) & (counts.T > 0), k=1)
    if both.any():
        print(f"{both.sum()} reversed training pairs, complement RMSE "
              f"{np.sqrt(np.mean((means[both] + means.T[both] - 10)**2)):.4f}")

    # Approximate the interaction matrix by a truncated SVD, scaling for
    # missing entries under the assumption of uniform pair sampling.
    residual = np.zeros_like(sums)
    np.add.at(residual, (a, b), y - 5 - strength[a] + strength[b])
    matrix = (residual - residual.T) / np.maximum(counts + counts.T, 1)
    density = np.mean((counts + counts.T) > 0)
    u, s, vt = np.linalg.svd(matrix / density, full_matrices=False)
    for rank in (4, 8, 16, 32):
        interaction = ((u[av, :rank] * s[:rank]) * vt[:rank, bv].T).sum(axis=1)
        report(f"Strength plus rank-{rank} interaction", base + interaction)


if __name__ == "__main__":
    main()
