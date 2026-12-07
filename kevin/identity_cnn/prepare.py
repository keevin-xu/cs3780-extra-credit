"""Build reproducible, pixel-disjoint image and battle splits from train.csv."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "artifacts"
SEED = 3780


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / "train.csv").open() as f:
        battles = list(csv.DictReader(f))
    labels = {}
    for row in battles:
        for role in (1, 2):
            path = row[f"noisy_image{role}"]
            label = int(row[f"pokemon_id{role}"] or 0)
            if label and labels.get(path, 0) not in (0, label):
                raise ValueError(f"Conflicting labels for {path}")
            labels[path] = label or labels.get(path, 0)

    paths = sorted(labels)
    pixels = np.lib.format.open_memmap(OUT / "pixels.npy", mode="w+", dtype="uint8",
                                        shape=(len(paths), 32, 32))
    digests = {}
    index = {}
    identities = []
    for path in paths:
        with Image.open(ROOT / path) as image:
            data = np.asarray(image.convert("L"))
        if data.shape != (32, 32):
            raise ValueError(path)
        digest = hashlib.sha256(data.tobytes()).digest()
        if digest not in digests:
            i = len(identities)
            digests[digest] = i
            pixels[i] = data
            identities.append(0)
        i = index[path] = digests[digest]
        if labels[path]:
            if identities[i] not in (0, labels[path]):
                raise ValueError(f"Conflicting identities for identical pixels: {path}")
            identities[i] = labels[path]
    pixels.flush()

    rng = np.random.default_rng(SEED)
    identities = np.asarray(identities, dtype=np.int16)
    validation = np.zeros(len(identities), dtype=bool)
    for identity in np.unique(identities):
        members = np.flatnonzero(identities == identity)
        validation[rng.choice(members, round(.2 * len(members)), replace=False)] = True
    np.savez(OUT / "images.npz", identities=identities, validation=validation)
    with (OUT / "image_index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("path", "pixel_index", "split", "observed_id"))
        for path in paths:
            i = index[path]
            writer.writerow((path, i, "validation" if validation[i] else "fit", labels[path] or ""))

    counts = defaultdict(Counter)
    seen_pairs = defaultdict(set)
    with (OUT / "battle_split.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("train_row_index", "image1_index", "image2_index", "split"))
        for row_id, row in enumerate(battles):
            a, b = (index[row[f"noisy_image{r}"]] for r in (1, 2))
            part = ("validation" if validation[a] else "fit") if validation[a] == validation[b] else "mixed"
            labeled = bool(row["pokemon_id1"] and row["pokemon_id2"])
            counts[part]["known_ids" if labeled else "missing_ids"] += 1
            if labeled:
                seen_pairs[part].add(tuple(sorted((identities[a], identities[b]))))
            writer.writerow((row_id, a, b, part))
    assert seen_pairs["fit"].isdisjoint(seen_pairs["validation"])
    summary = {"seed": SEED, "paths": len(paths), "distinct_pixels": len(identities), "battles": counts}
    for name, mask in (("fit", ~validation), ("validation", validation)):
        ids, num = np.unique(identities[mask & (identities > 0)], return_counts=True)
        summary[name] = {"unique_images": int(mask.sum()), "labeled_images": int(num.sum()),
                         "identities": len(ids), "min_per_id": int(num.min()), "max_per_id": int(num.max())}
    (OUT / "split.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
