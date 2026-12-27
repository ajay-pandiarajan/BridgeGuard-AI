import sys
import torch
from PIL import Image
from torchvision import transforms

from config import CHECKPOINT_PATH, IMAGE_SIZE, DEVICE, CLASS_NAMES
from model import BridgeGuardCNN


def load_model(checkpoint_path=CHECKPOINT_PATH):
    model = BridgeGuardCNN().to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_image(image_path: str, model=None):
    if model is None:
        model = load_model()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = torch.argmax(probs).item()

    return {
        "label": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx].item()) * 100.0,
        "probabilities": {
            CLASS_NAMES[i]: float(probs[i].item()) * 100.0
            for i in range(len(CLASS_NAMES))
        },
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_image>")
        sys.exit(1)

    result = predict_image(sys.argv[1])
    print(f"\nPrediction : {result['label']}")
    print(f"Confidence : {result['confidence']:.2f}%")
    print(f"Details    : {result['probabilities']}")
