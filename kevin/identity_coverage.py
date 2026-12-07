"""Audit train.csv identity supervision. Run with python3 kevin/identity_coverage.py."""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "train.csv"
IDENTITIES = range(1, 1026)  # Anonymous label range observed in the supplied train.csv.


@dataclass
class Coverage:
    battles: int = 0
    first: int = 0
    second: int = 0
    opponents: set = field(default_factory=set)
    image_paths: set = field(default_factory=set)

    def record(self, role, opponent, path):
        self.first += role == 1
        self.second += role == 2
        self.image_paths.add(path)
        if opponent is not None:
            self.opponents.add(opponent)

    def counts(self):
        return (self.battles, self.first, self.second, len(self.opponents), len(self.image_paths))


def pair_key(a, b):
    return (min(a, b) - 1) * len(IDENTITIES) + max(a, b) - 1


def read_ids(row):
    ids = tuple(int(row[k]) if row[k] else None for k in ("pokemon_id1", "pokemon_id2"))
    if any(i is not None and i not in IDENTITIES for i in ids):
        raise ValueError(f"Unexpected ID in {ids}")
    return ids


def main():
    pairs = set()
    ascending = 0
    labeled_paths = set()
    label_counts = [0, 0, 0]
    with TRAIN.open(newline="") as source:
        for row in csv.DictReader(source):
            a, b = read_ids(row)
            label_counts[int(a is not None) + int(b is not None)] += 1
            for role, identity in enumerate((a, b), 1):
                if identity is not None:
                    labeled_paths.add(row[f"noisy_image{role}"])
            if a is not None and b is not None:
                ascending += a < b
                pairs.add(pair_key(a, b))

    # Same sorted unordered keys, holdout size, and RNG as matchup_probe.py.
    valid = set(np.random.default_rng(3780).choice(sorted(pairs), len(pairs) // 5, replace=False))
    recovered = [0, 0, 0]
    groups = {part: {i: Coverage() for i in IDENTITIES} for part in ("all", "fit", "validation")}
    with TRAIN.open(newline="") as source:
        for row in csv.DictReader(source):
            a, b = read_ids(row)
            if a is None and b is None:
                hits = sum(row[f"noisy_image{role}"] in labeled_paths for role in (1, 2))
                recovered[hits] += 1
            parts = ["all"]
            if a is not None and b is not None:
                parts.append("validation" if pair_key(a, b) in valid else "fit")
            for part in parts:
                for i in {a, b} - {None}:
                    groups[part][i].battles += 1
                if a is not None:
                    groups[part][a].record(1, b, row["noisy_image1"])
                if b is not None:
                    groups[part][b].record(2, a, row["noisy_image2"])

    metrics = ("battles", "first", "second", "distinct_opponents", "distinct_image_paths")
    with (HERE / "identity_coverage.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["pokemon_id", *(f"{p}_{m}" for p in groups for m in metrics)])
        for i in IDENTITIES:
            writer.writerow([i, *(value for g in groups.values() for value in g[i].counts())])

    print(f"Rows with zero/one/two labels: {label_counts}; distinct unordered pairs: {len(pairs)}")
    print(f"Smaller ID first: {ascending}/{label_counts[2]} labeled rows")
    print(f"Unlabeled rows with 0/1/2 paths seen in labeled rows: {recovered}")
    shared = sum(len(groups["fit"][i].image_paths & groups["validation"][i].image_paths) for i in IDENTITIES)
    total = sum(len(entry.image_paths) for entry in groups["validation"].values())
    print(f"Validation image paths also seen in fit, counted per identity: {shared}/{total}")
    for part, group in groups.items():
        values = np.array([entry.counts() for entry in group.values()])
        battles = values[:, 0]
        print(f"\n{part}: absent={sum(battles == 0)}, 1–10={sum((battles > 0) & (battles <= 10))}, "
              f"11–50={sum((battles > 10) & (battles <= 50))}")
        for metric, column in zip(metrics, values.T):
            summary = np.percentile(column, [0, 5, 50, 95, 100])
            print(f"{metric}: min/p5/median/p95/max {summary.round(2).tolist()}, mean {column.mean():.2f}")


if __name__ == "__main__":
    main()
