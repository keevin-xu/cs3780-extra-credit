"""Train the Gate 1 grayscale ResNet and cache probabilities indexed by pixel_index."""
import argparse
import csv
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import OUT, SEED


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                                    nn.BatchNorm2d(cout), nn.ReLU(),
                                    nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.layers(x) + self.skip(x))


class IdentityCNN(nn.Sequential):
    def __init__(self, classes):
        super().__init__(nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                         Block(32, 32, 1), Block(32, 32, 1), Block(32, 64, 2), Block(64, 64, 1),
                         Block(64, 128, 2), Block(128, 128, 1), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(128, classes))


def save_state(state, filename):
    tmp = OUT / (filename + ".tmp")
    torch.save(state, tmp)
    tmp.replace(OUT / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    meta = np.load(OUT / "images.npz")
    ids, val = meta["identities"], meta["validation"]
    classes = np.unique(ids[ids > 0])
    labels = torch.tensor(np.searchsorted(classes, ids), device=device)
    pixels = torch.from_numpy(np.array(np.load(OUT / "pixels.npy", mmap_mode="r")[:len(ids)])).to(device)
    fit = np.flatnonzero((ids > 0) & ~val)
    held = np.flatnonzero((ids > 0) & val)
    model = IdentityCNN(len(classes)).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.0001)

    def forward(idx):
        x = pixels[idx].unsqueeze(1).float().div_(127.5).sub_(1)
        return model(x.contiguous(memory_format=torch.channels_last))

    @torch.inference_mode()
    def evaluate():
        model.eval()
        all_top = []
        losses = []
        for start in range(0, len(held), args.batch):
            idx = torch.as_tensor(held[start:start + args.batch], device=device)
            scores = forward(idx)
            losses.append(F.cross_entropy(scores, labels[idx], reduction="sum"))
            all_top.append(scores.topk(5).indices.cpu().numpy())
        top = classes[np.concatenate(all_top)]
        hits = top == ids[held, None]
        return top, {"top1": float(hits[:, 0].mean()), "top5": float(hits.any(1).mean()),
                     "cross_entropy": sum(losses).item() / len(held)}

    history = []
    if args.resume:
        state = torch.load(OUT / "latest.pt", map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
    print(f"Training {len(fit)} images, validating {len(held)}, device={device}", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        order = np.random.default_rng(SEED + epoch).permutation(fit)
        for offset in range(0, len(order), args.batch):
            idx = torch.as_tensor(order[offset:offset + args.batch], device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(idx), labels[idx])
            loss.backward()
            opt.step()
            if epoch == 1 and offset == args.batch * 19:
                print(f"First 20 batches: {time.monotonic()-start:.1f}s, loss={loss.item():.3f}", flush=True)
        scheduler.step()
        _, metrics = evaluate()
        best = not history or metrics["cross_entropy"] < min(e["cross_entropy"] for e in history)
        history.append(dict(epoch=epoch, seconds=round(time.monotonic()-start, 1), **metrics))
        if best:
            save_state({"model": model.state_dict(), "classes": classes.tolist(), "epoch": epoch}, "best.pt")
        save_state({"model": model.state_dict(), "opt": opt.state_dict(), "scheduler": scheduler.state_dict(),
                    "history": history}, "latest.pt")
        (OUT / "history.json").write_text(json.dumps(history, indent=2))
        print(history[-1], flush=True)

    best_state = torch.load(OUT / "best.pt", map_location=device)
    model.load_state_dict(best_state["model"])
    top, metrics = evaluate()
    actual, pred = ids[held], top[:, 0]
    errors, counts = np.unique(np.column_stack((actual[actual != pred], pred[actual != pred])), axis=0,
                               return_counts=True)
    with (OUT / "confusions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("actual_id", "predicted_id", "count"))
        for i in np.argsort(-counts, kind="stable"):
            writer.writerow((*errors[i], counts[i]))
    with (OUT / "accuracy_by_id.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("pokemon_id", "images", "top1_correct", "top5_correct"))
        for identity in classes:
            hits = top[actual == identity] == identity
            writer.writerow((identity, len(hits), hits[:, 0].sum(), hits.any(1).sum()))
    # Rows follow image_index.csv; columns follow class_ids.npy.
    cache = np.lib.format.open_memmap(OUT / "probabilities.tmp.npy", mode="w+", dtype="float16",
                                      shape=(len(ids), len(classes)))
    with torch.inference_mode():
        for start in range(0, len(ids), args.batch):
            idx = slice(start, min(len(ids), start + args.batch))
            cache[idx] = forward(idx).softmax(1).cpu().numpy()
    cache.flush()
    del cache
    (OUT / "probabilities.tmp.npy").replace(OUT / "probabilities.npy")
    np.save(OUT / "class_ids.npy", classes)
    (OUT / "metrics.json").write_text(json.dumps(dict(best_epoch=best_state["epoch"], **metrics), indent=2))
    print("Finished probability export.", flush=True)


if __name__ == "__main__":
    main()
