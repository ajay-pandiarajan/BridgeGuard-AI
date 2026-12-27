"""Final test evaluation. Run once, after training is finished."""
import json
import time

from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from torch.utils.data import DataLoader

from common import *


def main():
    paths, labels, groups = list_samples()
    test = split_indices(labels, groups)["test"]
    loader = DataLoader(CrackDataset(paths, labels, test, EVAL_TF), batch_size=32)
    model, threshold = load_trained()

    start = time.perf_counter()
    probs, actual = predict_probs(model, loader)
    ms = (time.perf_counter() - start) * 1000 / len(actual)
    preds = [int(p >= threshold) for p in probs]

    p, r, f1, _ = precision_recall_fscore_support(
        actual, preds, average="binary", zero_division=0)
    result = {
        "threshold": threshold,
        "accuracy": accuracy_score(actual, preds),
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "roc_auc": float(roc_auc_score(actual, probs)),
        "pr_auc": float(average_precision_score(actual, probs)),
        "confusion_matrix": confusion_matrix(actual, preds, labels=[0, 1]).tolist(),
        "ms_per_image_including_loading": ms,
    }
    print(json.dumps(result, indent=2))
    print(classification_report(actual, preds, labels=[0, 1],
                                target_names=CLASS_NAMES, zero_division=0))
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/test_v3.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
