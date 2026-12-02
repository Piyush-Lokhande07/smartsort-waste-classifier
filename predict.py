import json
import os
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image

BIN_MAP = {
    "cardboard": "Dry Recyclable (Blue Bin)",
    "glass": "Glass Recycling Bin",
    "metal": "Metal Recycling Bin",
    "paper": "Dry Recyclable (Blue Bin)",
    "plastic": "Plastic Recycling Bin",
    "trash": "General Waste (Black Bin)",
}

def load_model(model_path="waste_classifier.onnx", labels_path="class_names.json"):
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    with open(labels_path) as f:
        classes = json.load(f)
    return session, classes

def predict_image(image_path, session, classes):
    img = Image.open(image_path).convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.transpose((arr - mean) / std, (2, 0, 1))[None, ...]

    logits = session.run(None, {"input": inp})[0][0]
    exp = np.exp(logits - np.max(logits))
    probs = exp / np.sum(exp)
    top_idx = int(np.argmax(probs))
    label = classes[top_idx]
    return label, float(probs[top_idx]), BIN_MAP.get(label, "Unknown")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path_or_folder>")
        sys.exit(1)

    target = sys.argv[1]
    session, classes = load_model()
    valid_ext = (".jpg", ".jpeg", ".png", ".webp")

    if os.path.isdir(target):
        files = [os.path.join(target, f) for f in sorted(os.listdir(target)) if f.lower().endswith(valid_ext)]
    else:
        files = [target]

    print(f"\n{'Image':<28} {'Prediction':<12} {'Confidence':<12} {'Recommended Bin'}")
    print("-" * 80)
    for path in files:
        label, conf, bin_name = predict_image(path, session, classes)
        print(f"{os.path.basename(path):<28} {label.upper():<12} {conf:>6.1%}       {bin_name}")
