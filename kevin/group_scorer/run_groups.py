"""Gate 3b experiments: group scorer versus the tuned vector scorer.

Selection uses the same seeded 10% inner holdout of labeled fit + mixed battles as
vector_scorer_tuning/tune_vectors.py, so the development validation battles are only used for the final
comparison. Each pipeline fits all K memberships, optionally keeps the top L per identity and refits,
then alternates swap passes with short refits. Stages:
  0. parity: vectors only with the tuned settings, which should match the NumPy result (~1.152);
  A. groups alone (no vectors, no strength), clip output, K = 4, 8, 16, 32 with full K and L = 1, 2, 3;
  B. groups + tuned-size vectors for the two strongest K/L settings, vector penalty 0.5 / 2 / 8,
     then strength on for the best;
  C. sigmoid output for the strongest group-only and group + vector settings;
  D. two more seeds for the finalist.
The finalist and the vector baseline are refit on all fit + mixed battles and scored once on the 7,244
labeled validation battles; score tables are saved for image-only confirmation.

    kevin/identity_cnn/.venv/bin/python kevin/group_scorer/run_groups.py [--smoke]
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from group_model import GroupScorer, prune, rmse, swap_pass, train

HERE = Path(__file__).resolve().parent
KEVIN = HERE.parent
ROOT = KEVIN.parent
OUT = HERE / "artifacts"
VECTOR_SETTINGS = {"rank": 16, "lam": 0.5, "strength": False}   # tuned in vector_scorer_tuning


def load_data():
    with (ROOT / "train.csv").open() as f:
        battles = list(csv.DictReader(f))
    with (KEVIN / "identity_cnn" / "artifacts" / "battle_split.csv").open() as f:
        split = [r["split"] for r in csv.DictReader(f)]
    lab = [k for k, r in enumerate(battles) if r["pokemon_id1"]]
    a = np.array([int(battles[k]["pokemon_id1"]) - 1 for k in lab])
    b = np.array([int(battles[k]["pokemon_id2"]) - 1 for k in lab])
    y = np.array([float(battles[k]["result"]) for k in lab])
    part = np.array([split[k] for k in lab])
    dev, val = part != "validation", part == "validation"
    dev_idx = np.flatnonzero(dev)
    inner = np.zeros(len(y), dtype=bool)   # identical construction to tune_vectors.py
    inner[np.random.default_rng(3780).choice(dev_idx, len(dev_idx) // 10, replace=False)] = True
    t = lambda m: (torch.from_numpy(a[m]), torch.from_numpy(b[m]), torch.from_numpy(y[m]))
    return {"tr": t(dev & ~inner), "inner": t(inner), "dev": t(dev), "val": t(val)}


def run_pipeline(cfg, fit_set, eval_set, steps, log, full_model=None):
    """Full-K fit (or a copy of an already fitted full-K model with the same settings), then optional
    top-L pruning, refit, and swap rounds. Returns (model, entry)."""
    a, b, y = fit_set
    t = time.time()
    if full_model is not None:
        model = copy.deepcopy(full_model)
    else:
        model = GroupScorer(K=cfg["K"], rank=cfg["rank"], strength=cfg["strength"], output=cfg["output"], seed=cfg["seed"])
        train(model, a, b, y, steps["full"], cfg["lam"])
    phases = [{"phase": "full_K", "train_rmse": rmse(model, a, b, y), "eval_rmse": rmse(model, *eval_set)}]
    if cfg["K"] and cfg["L"]:
        prune(model, cfg["L"])
        train(model, a, b, y, steps["refit"], cfg["lam"])
        phases.append({"phase": f"top{cfg['L']}_refit", "train_rmse": rmse(model, a, b, y),
                       "eval_rmse": rmse(model, *eval_set)})
        for round_ in range(steps["swap_rounds"]):
            moved = swap_pass(model, a, b, y)
            if moved:
                train(model, a, b, y, steps["swap_refit"], cfg["lam"])
            phases.append({"phase": f"swap{round_ + 1}", "swaps": moved, "train_rmse": rmse(model, a, b, y),
                           "eval_rmse": rmse(model, *eval_set)})
            if not moved:
                break
    entry = {**cfg, "phases": phases, "final_eval_rmse": phases[-1]["eval_rmse"], "seconds": round(time.time() - t, 1)}
    if cfg["K"]:
        w = model.weights().detach()
        entry["groups_used"] = int((w.max(0).values > 0.05).sum())
        entry["mean_max_weight"] = float(w.max(1).values.mean())
    log(entry)
    return model, entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="every stage with a few steps, written to artifacts/smoke/")
    args = parser.parse_args()
    torch.set_num_threads(6)
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    data = load_data()
    assert len(data["inner"][2]) == 17755 and len(data["val"][2]) == 7244
    steps = ({"full": 20, "refit": 10, "swap_rounds": 1, "swap_refit": 5} if args.smoke else
             {"full": 1600, "refit": 800, "swap_rounds": 3, "swap_refit": 400})
    results = []
    log_path = out / "experiment_log.jsonl"
    log_path.write_text("")

    def log(entry):
        results.append(entry)
        with log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        brief = {k: entry[k] for k in ("stage", "K", "L", "rank", "lam", "strength", "output", "seed",
                                       "final_eval_rmse", "seconds")}
        brief["phases"] = [(p["phase"], round(p["eval_rmse"], 4), p.get("swaps")) for p in entry["phases"]]
        print(json.dumps(brief), flush=True)

    base = {"K": 0, "L": None, "rank": 0, "lam": 0.0, "strength": False, "output": "clip", "seed": 0}
    run = lambda stage, **kw: run_pipeline({**base, "stage": stage, **kw}, data["tr"], data["inner"], steps, log)[1]

    def run_branches(stage, Ls, **kw):
        """Fit full K once, then branch each L from a copy of that fit."""
        full, _ = run_pipeline({**base, "stage": stage, "L": None, **kw}, data["tr"], data["inner"], steps, log)
        for L in Ls:
            run_pipeline({**base, "stage": stage, "L": L, **kw}, data["tr"], data["inner"], steps, log, full_model=full)

    run("0_vectors_parity", **VECTOR_SETTINGS)
    # A. Groups alone.
    for K in (4, 8, 16, 32):
        run_branches("A_groups_only", [L for L in (1, 2, 3) if L < K], K=K)
    a_best = sorted((e for e in results if e["stage"] == "A_groups_only"), key=lambda e: e["final_eval_rmse"])
    top2 = []
    for e in a_best:
        if (e["K"], e["L"]) not in top2:
            top2.append((e["K"], e["L"]))
        if len(top2) == 2:
            break
    # B. Groups + individual vectors.
    for lam in (0.5, 2.0, 8.0):
        for K in sorted({K for K, _ in top2}):
            Ls = [L for K2, L in top2 if K2 == K and L is not None]
            if any(K2 == K and L is None for K2, L in top2):
                run_branches("B_groups_vectors", Ls, K=K, rank=16, lam=lam)
            else:   # branch only the selected Ls; the shared full-K fit is logged under its own stage
                full, _ = run_pipeline({**base, "stage": "B_full_for_branch", "K": K, "L": None, "rank": 16, "lam": lam},
                                       data["tr"], data["inner"], steps, log)
                for L in Ls:
                    run_pipeline({**base, "stage": "B_groups_vectors", "K": K, "L": L, "rank": 16, "lam": lam},
                                 data["tr"], data["inner"], steps, log, full_model=full)
    b_best = min((e for e in results if e["stage"] == "B_groups_vectors"), key=lambda e: e["final_eval_rmse"])
    core = {k: b_best[k] for k in ("K", "L", "rank", "lam")}
    run("B_strength", **core, strength=True)
    # C. Sigmoid output.
    a1 = a_best[0]
    run("C_sigmoid", K=a1["K"], L=a1["L"], output="sigmoid")
    cand = min((e for e in results if e["stage"] in ("B_groups_vectors", "B_strength")), key=lambda e: e["final_eval_rmse"])
    cand_core = {k: cand[k] for k in ("K", "L", "rank", "lam", "strength")}
    run("C_sigmoid", **cand_core, output="sigmoid")
    run("C_sigmoid", **VECTOR_SETTINGS, output="sigmoid")
    # D. Seeds for the finalist among group models.
    group_runs = [e for e in results if e["K"] and e["stage"] != "D_seed"]
    fin = min(group_runs, key=lambda e: e["final_eval_rmse"])
    fin_cfg = {k: fin[k] for k in ("K", "L", "rank", "lam", "strength", "output")}
    for seed in (1, 2):
        run("D_seed", **fin_cfg, seed=seed)

    # Final: refit the group finalist and the vector baseline on all fit + mixed battles; score validation once.
    vec_out = min((e for e in results if e["K"] == 0), key=lambda e: e["final_eval_rmse"])["output"]
    finals = {}
    for name, cfg in (("vectors_tuned", {**base, **VECTOR_SETTINGS, "output": vec_out}),
                      ("group_finalist", {**base, **fin_cfg})):
        model, entry = run_pipeline({**cfg, "stage": f"final_{name}"}, data["dev"], data["val"], steps, log)
        S = model.score_table()
        off = ~np.eye(len(S), dtype=bool)
        finals[name] = {"settings": {k: cfg[k] for k in ("K", "L", "rank", "lam", "strength", "output")},
                        "validation_rmse_true_ids": entry["final_eval_rmse"],
                        "max_reversal_error": float(np.abs(S + S.T - 10)[off].max())}
        np.savez(out / f"{name}_fit_plus_mixed.npz", S=S.astype(np.float32))
        if name == "group_finalist":
            torch.save(model.state_dict(), out / "group_finalist_fit_plus_mixed.pt")
    summary = {"inner_holdout_rows": 17755, "group_finalist_inner": fin, "finals": finals}
    (out / "results.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=2))
    print(json.dumps(summary["finals"], indent=2))


if __name__ == "__main__":
    main()
