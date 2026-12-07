"""Check direct reversal evidence and compare two known-ID scoring assumptions."""
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from fit_interactions import fit

TRAIN = Path(__file__).resolve().parent.parent / "train.csv"


def fit_directional(a, b, y, n, rank):
    """Separate vectors and intercepts for each identity's first and second roles."""
    dim = 2 * rank + 2
    params = np.random.default_rng(1025).normal(0, 0.1, (n, dim))
    params[:, -2:] = 0
    mean = np.zeros_like(params)
    variance = np.zeros_like(params)
    for step in range(1, 401):
        left, right = params[:, :rank], params[:, rank:2 * rank]
        pred = (left[a] * right[b]).sum(axis=1) + params[a, -2] + params[b, -1]
        residual = pred - y
        residual[((pred >= 5) & (y == 5)) | ((pred <= -5) & (y == -5))] = 0
        mat = coo_matrix((residual, (a, b)), shape=(n, n)).tocsr()
        grad = np.column_stack((mat @ right, mat.T @ left, np.asarray(mat.sum(axis=1)).ravel(),
                                np.asarray(mat.sum(axis=0)).ravel())) + 2 * params
        mean = .9 * mean + .1 * grad
        variance = .999 * variance + .001 * grad**2
        params -= .035 * (mean / (1 - .9**step)) / (np.sqrt(variance / (1 - .999**step)) + 1e-8)
    return params


def main():
    images = set()
    rows = []
    with TRAIN.open(newline="") as source:
        for row in csv.DictReader(source):
            images.add((row["noisy_image1"], row["noisy_image2"]))
            if row["pokemon_id1"] and row["pokemon_id2"]:
                rows.append((int(row["pokemon_id1"]), int(row["pokemon_id2"]), float(row["result"])))
    a, b, y = np.array(rows).T
    directed = set(zip(a, b))
    print("Distinct reversed ID pairs:", sum((j, i) in directed for i, j in directed if i < j))
    print("Distinct reversed image-path pairs (all training rows):",
          sum((j, i) in images for i, j in images if i < j))
    print("Ascending, tied, descending labeled rows:", int(sum(a < b)), int(sum(a == b)), int(sum(a > b)))
    ids, indices = np.unique(np.r_[a, b], return_inverse=True)
    a, b = np.split(indices, 2)
    n = len(ids)
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    pairs = np.unique(keys)
    valid = np.isin(keys, np.random.default_rng(3780).choice(pairs, len(pairs) // 5, replace=False))
    train = (a[~valid], b[~valid], y[~valid] - 5, n)
    i, j, target = a[valid], b[valid], y[valid]
    print("Validation rows:", len(target), flush=True)
    x, z, s = fit(*train, use_strength=True)
    prediction = 5 + s[i] - s[j] + (x[i] * z[j] - z[i] * x[j]).sum(axis=1)
    print("Complementary, rank <=16:", np.sqrt(np.mean((prediction.clip(0, 10) - target)**2)), flush=True)
    for rank in (8, 16):
        params = fit_directional(*train, rank)
        left, right = params[:, :rank], params[:, rank:2 * rank]
        pred = 5 + (left[i] * right[j]).sum(axis=1) + params[i, -2] + params[j, -1]
        print(f"Directional, rank {rank}:", np.sqrt(np.mean((pred.clip(0, 10) - target)**2)), flush=True)


if __name__ == "__main__":
    main()
