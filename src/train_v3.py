"""Train MobileNetV3-Small. The test split is never used here."""
import argparse
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import *


def best_threshold(actual, probs):
    """Threshold with the best F2 (recall counts more than precision)."""
    precision, recall, thresholds = precision_recall_curve(actual, probs)
    p, r = precision[:-1], recall[:-1]
    f2 = 5 * p * r / np.maximum(4 * p + r, 1e-9)
    i = int(np.argmax(f2))
    return float(thresholds[i]), float(p[i]), float(r[i]), float(f2[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="testing only")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    paths, labels, groups = list_samples()
    split = split_indices(labels, groups)
    for name, idx in split.items():
        print(f"{name}: {len(idx)} images, {sum(labels[i] for i in idx)} cracked")

    train_loader = DataLoader(
        CrackDataset(paths, labels, split["train"], TRAIN_TF),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(
        CrackDataset(paths, labels, split["val"], EVAL_TF),
        batch_size=args.batch_size, num_workers=args.workers)

    # One imbalance method only: softened (square root) class weight
    cracked = sum(labels[i] for i in split["train"])
    ratio = (len(split["train"]) - cracked) / cracked
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, ratio ** 0.5]).to(DEVICE))

    model = build_model(pretrained=not args.no_pretrained).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    start, best_ap = 0, -1.0
    if args.resume:
        if not LAST_CHECKPOINT.exists():
            raise SystemExit("Nothing to resume. Run without --resume.")
        last = torch.load(LAST_CHECKPOINT, map_location=DEVICE, weights_only=True)
        model.load_state_dict(last["model_state_dict"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        start, best_ap = last["epoch"], last["best_ap"]

    CHECKPOINT.parent.mkdir(exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    history = ROOT / "outputs/history_v3.csv"
    if start == 0:
        history.write_text("epoch,train_loss,pr_auc,threshold,precision,recall,f2\n")

    print("Device:", DEVICE)
    for epoch in range(start, args.epochs):
        model.train()
        total = 0.0
        for images, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            images, y = images.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scheduler.step()

        probs, actual = predict_probs(model, val_loader)
        score = float(average_precision_score(actual, probs))
        threshold, p, r, f2 = best_threshold(actual, probs)
        loss_avg = total / len(split["train"])
        print(f"loss {loss_avg:.4f} | PR-AUC {score:.4f} | threshold {threshold:.3f}"
              f" | precision {p:.4f} | recall {r:.4f} | F2 {f2:.4f}")
        with open(history, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, loss_avg, score, threshold, p, r, f2])

        if score > best_ap:
            best_ap = score
            torch.save({"model_state_dict": model.state_dict(),
                        "threshold": threshold, "epoch": epoch + 1,
                        "val_pr_auc": score}, CHECKPOINT)
            print("Saved best model")
        torch.save({"model_state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1, "best_ap": best_ap}, LAST_CHECKPOINT)


if __name__ == "__main__":
    main()
