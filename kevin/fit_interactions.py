"""Compare cyclic matchup factors with and without additive strength."""
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parent.parent


def fit(a, b, y, n, use_strength):
    rng = np.random.default_rng(1025)
    # Two vectors per identity. Swapping opponents negates the interaction.
    x, z = rng.normal(0, 0.1, (2, n, 8))
    strength = np.zeros(n)
    moments = np.zeros((2, n, 17))
    for step in range(1, 401):
        interaction = (x[a] * z[b] - z[a] * x[b]).sum(axis=1)
        pred = interaction + strength[a] - strength[b]
        residual = pred - y
        residual[(pred >= 5) & (y == 5) | (pred <= -5) & (y == -5)] = 0
        # At the score bounds the target only constrains one side.
        mat = coo_matrix((residual, (a, b)), shape=(n, n)).tocsr()
        skew = mat - mat.T
        gs = np.asarray(skew.sum(axis=1)).ravel() * use_strength
        grad = np.column_stack((skew @ z, -skew @ x, gs))
        params = np.column_stack((x, z, strength))
        grad += 2 * params
        moments[0] = .9 * moments[0] + .1 * grad
        moments[1] = .999 * moments[1] + .001 * grad**2
        params -= .035 * (moments[0] / (1 - .9**step)) / (
            np.sqrt(moments[1] / (1 - .999**step)) + 1e-8)
        x, z, strength = params[:, :8], params[:, 8:16], params[:, 16]
    return x, z, strength


def main():
    with (ROOT / 'train.csv').open() as f:
        rows = [(int(r['pokemon_id1']), int(r['pokemon_id2']), float(r['result']))
                for r in csv.DictReader(f) if r['pokemon_id1'] and r['pokemon_id2']]
    a, b, y = np.array(rows).T
    ids, indices = np.unique(np.r_[a, b], return_inverse=True)
    a, b = np.split(indices, 2)
    keys = np.minimum(a, b) * len(ids) + np.maximum(a, b)
    pairs = np.unique(keys)
    valid = np.isin(keys, np.random.default_rng(3780).choice(pairs, len(pairs)//5, replace=False))
    for use_strength in (False, True):
        x, z, s = fit(a[~valid], b[~valid], y[~valid]-5, len(ids), use_strength)
        i, j = a[valid], b[valid]
        pred = 5 + s[i] - s[j] + (x[i]*z[j] - z[i]*x[j]).sum(axis=1)
        print(use_strength, np.mean((np.clip(pred, 0, 10)-y[valid])**2)**.5, flush=True)


if __name__ == '__main__':
    main()
