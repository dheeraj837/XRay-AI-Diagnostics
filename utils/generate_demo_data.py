"""
Generate demo data, sample synthetic X-ray images, and pretrain models.
Run once on first startup.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import sys
import json

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_synthetic_xray(condition="normal", size=(512, 512), seed=42):
    """
    Generate a synthetic grayscale chest X-ray-like image for demo.
    Not medically accurate — for UI demonstration only.
    """
    rng = np.random.RandomState(seed)

    # Base lung field
    img = np.zeros(size, dtype=np.float32)

    # Background (dark chest)
    img[:] = 0.08

    # Ribcage outline effect
    for i in range(6):
        y = int(size[0] * (0.25 + i * 0.1))
        img[y:y+3, int(size[1]*0.12):int(size[1]*0.88)] = 0.25 + rng.uniform(-0.05, 0.05)

    # Left lung
    center_l = (size[0]//2, size[1]//3)
    for y in range(size[0]):
        for x in range(size[1]):
            dist = np.sqrt(((y - center_l[0]*0.95) / (size[0]*0.38))**2 +
                           ((x - center_l[1]) / (size[1]*0.2))**2)
            if dist < 1:
                img[y, x] = max(img[y, x], 0.55 * (1 - dist * 0.4) + rng.uniform(-0.05, 0.05))

    # Right lung
    center_r = (size[0]//2, 2*size[1]//3)
    for y in range(size[0]):
        for x in range(size[1]):
            dist = np.sqrt(((y - center_r[0]*0.95) / (size[0]*0.38))**2 +
                           ((x - center_r[1]) / (size[1]*0.2))**2)
            if dist < 1:
                img[y, x] = max(img[y, x], 0.55 * (1 - dist * 0.4) + rng.uniform(-0.05, 0.05))

    # Heart shadow
    hc = (int(size[0]*0.5), int(size[1]*0.48))
    for y in range(size[0]):
        for x in range(size[1]):
            dist = np.sqrt(((y - hc[0]) / (size[0]*0.2))**2 +
                           ((x - hc[1]) / (size[1]*0.13))**2)
            if dist < 1:
                img[y, x] = max(img[y, x], 0.35 * (1 - dist * 0.3))

    # Condition-specific modifications
    if condition == "pneumonia":
        # Patchy consolidation in right lower lobe
        cx, cy = int(size[0]*0.7), int(size[1]*0.62)
        for y in range(cx-60, cx+60):
            for x in range(cy-50, cy+50):
                if 0 <= y < size[0] and 0 <= x < size[1]:
                    dist = np.sqrt(((y-cx)/60)**2 + ((x-cy)/50)**2)
                    if dist < 1:
                        img[y, x] = min(1.0, img[y, x] + 0.35 * (1 - dist) + rng.uniform(0, 0.1))

    elif condition == "pleural_effusion":
        # Blunting of right costophrenic angle
        img[int(size[0]*0.75):, int(size[1]*0.58):int(size[1]*0.82)] = 0.45

    elif condition == "cardiomegaly":
        # Enlarged heart
        hc = (int(size[0]*0.5), int(size[1]*0.48))
        for y in range(size[0]):
            for x in range(size[1]):
                dist = np.sqrt(((y - hc[0]) / (size[0]*0.33))**2 +
                               ((x - hc[1]) / (size[1]*0.22))**2)
                if dist < 1:
                    img[y, x] = max(img[y, x], 0.4 * (1 - dist * 0.2))

    elif condition == "pneumothorax":
        # Visceral pleural line right side
        img[int(size[0]*0.2):int(size[0]*0.8),
            int(size[1]*0.78):int(size[1]*0.82)] = 0.7
        img[int(size[0]*0.2):int(size[0]*0.8),
            int(size[1]*0.82):int(size[1]*0.88)] = 0.1

    # Add noise
    img += rng.normal(0, 0.03, size)
    img = np.clip(img, 0, 1)

    # Convert to PIL (RGB for model compatibility)
    img_uint8 = (img * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_uint8).convert("RGB")

    # Slight blur (simulate X-ray softness)
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=1.2))

    return pil_img


def save_sample_images(output_dir="data/sample_images"):
    """Generate and save sample X-ray images for each condition."""
    os.makedirs(output_dir, exist_ok=True)

    conditions = {
        "normal": "Normal Chest X-Ray",
        "pneumonia": "Pneumonia",
        "pleural_effusion": "Pleural Effusion",
        "cardiomegaly": "Cardiomegaly",
        "pneumothorax": "Pneumothorax",
    }

    saved = []
    for condition, label in conditions.items():
        for i in range(2):
            img = generate_synthetic_xray(condition=condition, seed=42 + i * 7)
            fname = f"{condition}_{i+1}.png"
            fpath = os.path.join(output_dir, fname)
            img.save(fpath)
            saved.append({"file": fname, "condition": condition, "label": label})
            print(f"  Saved: {fpath}")

    # Save manifest
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(saved, f, indent=2)

    return saved


def pretrain_mlp(model_path="models/clinical_mlp.pth", scaler_path="models/clinical_scaler.pkl"):
    """Pre-train the MLP model on synthetic data so it's ready on first load."""
    if os.path.exists(model_path):
        print(f"[Pretraining] MLP model already exists at {model_path}. Skipping.")
        return

    print("[Pretraining] Training MLP model on synthetic data...")
    os.makedirs("models", exist_ok=True)

    try:
        from models.mlp_model import ClinicalPredictor, _generate_synthetic_data
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Pretraining] Using device: {device}")

        predictor = ClinicalPredictor(device=device, model_path=model_path, scaler_path=scaler_path)
        X, y = _generate_synthetic_data(n_samples=3000)
        predictor.train(X, y, epochs=80)
        print("[Pretraining] MLP training complete.")
    except Exception as e:
        print(f"[Pretraining] Could not pretrain MLP: {e}")


def pretrain_cnn(model_path="models/xray_cnn.pth"):
    """Initialize and save CNN model weights."""
    if os.path.exists(model_path):
        print(f"[Pretraining] CNN model already exists at {model_path}. Skipping.")
        return

    print("[Pretraining] Initializing CNN model...")
    os.makedirs("models", exist_ok=True)

    try:
        import torch
        from models.cnn_model import XRayCNN

        model = XRayCNN(pretrained=False)
        torch.save(model.state_dict(), model_path)
        print(f"[Pretraining] CNN model saved to {model_path}")
    except Exception as e:
        print(f"[Pretraining] Could not initialize CNN: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("  XRay AI — Demo Data Generation")
    print("=" * 60)

    print("\n[1/3] Generating sample X-ray images...")
    save_sample_images()

    print("\n[2/3] Initializing CNN model...")
    pretrain_cnn()

    print("\n[3/3] Pre-training clinical MLP...")
    pretrain_mlp()

    print("\n✅ Demo data generation complete!")
