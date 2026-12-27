import sys

import torch
from PIL import Image

from common import CLASS_NAMES, DEVICE, EVAL_TF, load_trained


def predict_image(image, model, threshold):
    """image: a PIL image. Returns label, confidence and probabilities."""
    x = EVAL_TF(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        crack = torch.softmax(model(x), dim=1)[0, 1].item()
    label = CLASS_NAMES[int(crack >= threshold)]
    probs = {"Uncracked": (1 - crack) * 100, "Cracked": crack * 100}
    return {"label": label, "confidence": probs[label], "probabilities": probs,
            "crack_threshold": threshold * 100}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/predict.py <image>")
    model, threshold = load_trained()
    with Image.open(sys.argv[1]) as im:
        print(predict_image(im, model, threshold))
