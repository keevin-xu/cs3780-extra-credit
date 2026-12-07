"""Group matchup scorer (Gate 3b): memberships over K groups, an antisymmetric K x K table,
optional individual vectors, and optional strength.

    z(A, B) = wA' T wB + dot(xA, zB) - dot(zA, xB) + sA - sB,   w = softmax(membership logits)
    score   = clip(5 + z, 0, 10)   or   10 * sigmoid(z)

T[g, h] = -T[h, g] with a zero diagonal, so every term changes sign when A and B swap and
score(B, A) = 10 - score(A, B). Losses are sums over battles plus lam * (sum of squared x, z, s),
matching the NumPy vector scorer. The clip model zeroes the residual when the raw prediction is past
a bound on the same side as an endpoint label.
"""
import numpy as np
import torch

N = 1025


class GroupScorer(torch.nn.Module):
    def __init__(self, K=0, rank=0, strength=False, output="clip", seed=0, logit_std=0.1, vec_std=0.1):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.K, self.rank, self.use_strength, self.output = K, rank, strength, output
        if K:
            self.logits = torch.nn.Parameter(torch.randn(N, K, generator=g, dtype=torch.float64) * logit_std)
            self.T_free = torch.nn.Parameter(torch.zeros(K, K, dtype=torch.float64))
            self.register_buffer("mask", torch.ones(N, K, dtype=torch.bool))
        if rank:
            self.x = torch.nn.Parameter(torch.randn(N, rank, generator=g, dtype=torch.float64) * vec_std)
            self.z = torch.nn.Parameter(torch.randn(N, rank, generator=g, dtype=torch.float64) * vec_std)
        if strength:
            self.s = torch.nn.Parameter(torch.zeros(N, dtype=torch.float64))

    def table(self):
        upper = torch.triu(self.T_free, 1)
        return upper - upper.T

    def weights(self):
        return torch.softmax(self.logits.masked_fill(~self.mask, float("-inf")), dim=1)

    def advantage(self, a, b):
        z = torch.zeros(len(a), dtype=torch.float64)
        if self.K:
            w = self.weights()
            z = z + ((w[a] @ self.table()) * w[b]).sum(1)
        if self.rank:
            z = z + (self.x[a] * self.z[b] - self.z[a] * self.x[b]).sum(1)
        if self.use_strength:
            z = z + self.s[a] - self.s[b]
        return z

    def score_from_advantage(self, z):
        return torch.clamp(5 + z, 0, 10) if self.output == "clip" else 10 * torch.sigmoid(z)

    def penalty(self):
        p = torch.zeros((), dtype=torch.float64)
        if self.rank:
            p = p + (self.x ** 2).sum() + (self.z ** 2).sum()
        if self.use_strength:
            p = p + (self.s ** 2).sum()
        return p

    @torch.no_grad()
    def score_table(self):
        """Bounded score for every ordered identity pair, row = first identity."""
        idx = torch.arange(N)
        a, b = idx.repeat_interleave(N), idx.repeat(N)
        return self.score_from_advantage(self.advantage(a, b)).reshape(N, N).numpy()


def data_loss_per_battle(model, z, y):
    if model.output == "clip":
        raw = 5 + z
        r = raw - y
        r = torch.where(((raw >= 10) & (y == 10)) | ((raw <= 0) & (y == 0)), torch.zeros_like(r), r)
        return 0.5 * r ** 2
    return 0.5 * (10 * torch.sigmoid(z) - y) ** 2


def train(model, a, b, y, steps, lam, lr=0.035):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = data_loss_per_battle(model, model.advantage(a, b), y).sum() + lam * model.penalty()
        loss.backward()
        opt.step()
    return float(loss.detach())


@torch.no_grad()
def rmse(model, a, b, y):
    return float(torch.sqrt(((model.score_from_advantage(model.advantage(a, b)) - y) ** 2).mean()))


@torch.no_grad()
def prune(model, L):
    """Keep each identity's L largest membership weights; softmax over the kept logits renormalizes them."""
    top = model.weights().topk(L, dim=1).indices
    model.mask.zero_()
    model.mask.scatter_(1, top, True)


@torch.no_grad()
def swap_pass(model, a, b, y, min_gain=1e-6):
    """Try moving one retained group's weight to an unretained group, one identity at a time in parallel.

    For each identity, every (retained slot, candidate group) replacement is scored by that identity's own
    data loss over its training battles, holding every other identity fixed. The best improving swap is
    applied; the moved logit keeps its value, so the weight is unchanged. Returns the number of swaps.
    """
    w = model.weights()
    T = model.table()
    z = model.advantage(a, b)
    base = data_loss_per_battle(model, z, y)
    cur = torch.zeros(N, dtype=torch.float64).index_add_(0, a, base).index_add_(0, b, base)
    u = w[b] @ T.T          # u[n, g] = T[g, :] . wB  (A's group term if A were entirely in g)
    v = w[a] @ T            # v[n, g] = wA . T[:, g]  (group term if B were entirely in g)
    best_gain = torch.zeros(N, dtype=torch.float64)
    best_old = torch.full((N,), -1, dtype=torch.long)
    best_new = torch.full((N,), -1, dtype=torch.long)
    kept = model.mask.nonzero()     # rows (identity, group), ordered by identity
    L = int(model.mask.sum(1).max())
    slots = kept[:, 1].reshape(N, L)
    for j in range(L):
        old = slots[:, j]
        wa, wb = w[a, old[a]], w[b, old[b]]
        za = z[:, None] + wa[:, None] * (u - u.gather(1, old[a][:, None]))
        zb = z[:, None] + wb[:, None] * (v - v.gather(1, old[b][:, None]))
        la = data_loss_per_battle(model, za, y[:, None])
        lb = data_loss_per_battle(model, zb, y[:, None])
        # Loss of each identity's other-role battles stays at base; add its changed-role battles.
        tot_a = torch.zeros(N, model.K, dtype=torch.float64).index_add_(0, a, la - base[:, None])
        tot_b = torch.zeros(N, model.K, dtype=torch.float64).index_add_(0, b, lb - base[:, None])
        gain = -(tot_a + tot_b)
        gain[model.mask] = -np.inf   # candidates must be unretained groups
        g_best, g_idx = gain.max(1)
        better = g_best > best_gain
        best_gain = torch.where(better, g_best, best_gain)
        best_old = torch.where(better, old, best_old)
        best_new = torch.where(better, g_idx, best_new)
    move = (best_gain > min_gain * torch.clamp(cur, min=1.0)).nonzero().ravel()
    for i in move.tolist():
        o, n_ = int(best_old[i]), int(best_new[i])
        model.logits[i, n_] = model.logits[i, o]
        model.mask[i, o] = False
        model.mask[i, n_] = True
    return len(move)
