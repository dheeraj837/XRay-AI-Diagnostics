"""
MLP-based Tabular Clinical Data Predictor
Predicts cardiac/pulmonary risk from patient vitals and clinical measurements.
CUDA-accelerated with batch normalization and dropout regularization.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import shap


# Feature definitions
FEATURE_NAMES = [
    "Age",
    "Sex (0=F, 1=M)",
    "Chest Pain Type (0-3)",
    "Resting BP (mmHg)",
    "Cholesterol (mg/dL)",
    "Fasting Blood Sugar > 120",
    "Resting ECG (0-2)",
    "Max Heart Rate",
    "Exercise Induced Angina",
    "ST Depression",
    "ST Slope (0-2)",
    "Num Major Vessels (0-3)",
    "Thal (1=normal, 2=fixed, 3=reversible)",
    "BMI",
    "SpO2 (%)",
]

FEATURE_KEYS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "bmi", "spo2"
]

RISK_LABELS = ["Low Risk", "Moderate Risk", "High Risk"]


class ClinicalMLP(nn.Module):
    """
    Multi-layer Perceptron for clinical tabular data.
    Architecture: Input → BN → [FC → BN → ReLU → Dropout] × 4 → Output
    """

    def __init__(self, input_dim=len(FEATURE_KEYS), hidden_dims=None, num_classes=3, dropout=0.3):
        super(ClinicalMLP, self).__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128, 64, 32]

        self.input_bn = nn.BatchNorm1d(input_dim)

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),  # GELU outperforms ReLU for tabular data
                nn.Dropout(dropout),
            ])
            in_dim = h_dim

        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(in_dim, num_classes)

        # Weight initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.input_bn(x)
        x = self.hidden(x)
        return self.output(x)


class ClinicalPredictor:
    """
    Wrapper that combines the MLP model with preprocessing and SHAP explainability.
    """

    def __init__(self, device="cpu", model_path="models/clinical_mlp.pth",
                 scaler_path="models/clinical_scaler.pkl"):
        self.device = device
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = StandardScaler()
        self.explainer = None
        self.background_data = None

    def _build_model(self):
        model = ClinicalMLP(
            input_dim=len(FEATURE_KEYS),
            hidden_dims=[256, 128, 64, 32],
            num_classes=len(RISK_LABELS),
            dropout=0.3
        )
        return model.to(self.device)

    def load_or_train(self, X_train=None, y_train=None):
        """Load saved model or train a new one."""
        self.model = self._build_model()

        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.scaler = joblib.load(self.scaler_path)
                # Load background for SHAP if saved
                bg_path = self.model_path.replace(".pth", "_bg.npy")
                if os.path.exists(bg_path):
                    self.background_data = np.load(bg_path)
                print("[MLP] Loaded clinical model from disk.")
                self.model.eval()
                self._build_explainer()
                return
            except Exception as e:
                print(f"[MLP] Could not load model: {e}. Will train fresh.")

        if X_train is not None and y_train is not None:
            self.train(X_train, y_train)
        else:
            # Generate synthetic training data and train
            print("[MLP] Generating synthetic training data...")
            X_train, y_train = _generate_synthetic_data(n_samples=2000)
            self.train(X_train, y_train)

    def train(self, X_train, y_train, epochs=100, batch_size=64, lr=1e-3):
        """Train the MLP on clinical data."""
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)
        X_val_split, y_val_split = None, None

        # Split
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, y_train, test_size=0.15, random_state=42, stratify=y_train
        )

        # Save background data for SHAP (subset of training)
        self.background_data = X_tr[:100]

        # Tensors
        X_tr_t = torch.FloatTensor(X_tr).to(self.device)
        y_tr_t = torch.LongTensor(y_tr).to(self.device)
        X_val_t = torch.FloatTensor(X_val).to(self.device)
        y_val_t = torch.LongTensor(y_val).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0
        best_state = None

        self.model.train()
        for epoch in range(epochs):
            # Mini-batch training
            perm = torch.randperm(len(X_tr_t))
            total_loss = 0
            for i in range(0, len(X_tr_t), batch_size):
                idx = perm[i:i + batch_size]
                xb, yb = X_tr_t[idx], y_tr_t[idx]
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()

            # Validation
            if (epoch + 1) % 10 == 0:
                self.model.eval()
                with torch.no_grad():
                    val_preds = self.model(X_val_t).argmax(dim=1)
                    val_acc = (val_preds == y_val_t).float().mean().item()
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                print(f"  Epoch {epoch+1:3d}: loss={total_loss:.3f} | val_acc={val_acc:.4f}")
                self.model.train()

        print(f"[MLP] Training complete. Best val acc: {best_val_acc:.4f}")

        # Restore best weights
        if best_state:
            self.model.load_state_dict(best_state)
        self.model.eval()

        # Save
        os.makedirs(os.path.dirname(self.model_path) if os.path.dirname(self.model_path) else ".", exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict(), "val_acc": best_val_acc}, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        np.save(self.model_path.replace(".pth", "_bg.npy"), self.background_data)

        self._build_explainer()

    def _build_explainer(self):
        """Build SHAP DeepExplainer."""
        if self.background_data is None:
            return
        try:
            bg_tensor = torch.FloatTensor(self.background_data).to(self.device)

            def model_predict(x):
                self.model.eval()
                with torch.no_grad():
                    out = torch.softmax(self.model(x), dim=1)
                return out

            self.explainer = shap.DeepExplainer(self.model, bg_tensor)
            print("[SHAP] DeepExplainer built successfully.")
        except Exception as e:
            print(f"[SHAP] Could not build DeepExplainer: {e}. Will use KernelExplainer.")
            self._build_kernel_explainer()

    def _build_kernel_explainer(self):
        """Fallback: SHAP KernelExplainer."""
        if self.background_data is None:
            return

        def predict_fn(x):
            tensor = torch.FloatTensor(x).to(self.device)
            self.model.eval()
            with torch.no_grad():
                probs = torch.softmax(self.model(tensor), dim=1).cpu().numpy()
            return probs

        self.explainer = shap.KernelExplainer(predict_fn, self.background_data[:20])
        print("[SHAP] KernelExplainer built as fallback.")

    def predict(self, features_dict):
        """
        Predict risk level from a dict of feature values.
        Returns full prediction results with SHAP explanations.
        """
        # Build feature vector
        x = np.array([[features_dict.get(k, 0) for k in FEATURE_KEYS]], dtype=np.float32)
        x_scaled = self.scaler.transform(x)

        tensor = torch.FloatTensor(x_scaled).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_class = int(np.argmax(probs))
        shap_values = self._get_shap_values(x_scaled)

        return {
            "predicted_class": pred_class,
            "predicted_label": RISK_LABELS[pred_class],
            "probabilities": {label: float(prob) for label, prob in zip(RISK_LABELS, probs)},
            "shap_values": shap_values,
            "feature_names": FEATURE_NAMES,
            "feature_values": [features_dict.get(k, 0) for k in FEATURE_KEYS],
        }

    def _get_shap_values(self, x_scaled):
        """Compute SHAP values for a single sample."""
        if self.explainer is None:
            return None
        try:
            if isinstance(self.explainer, shap.DeepExplainer):
                tensor = torch.FloatTensor(x_scaled).to(self.device)
                sv = self.explainer.shap_values(tensor)
                if isinstance(sv, list):
                    return [s[0] for s in sv]
                return sv[0]
            else:
                sv = self.explainer.shap_values(x_scaled, nsamples=50)
                if isinstance(sv, list):
                    return [s[0] for s in sv]
                return sv[0]
        except Exception as e:
            print(f"[SHAP] Error computing values: {e}")
            return None


def _generate_synthetic_data(n_samples=2000, random_state=42):
    """Generate synthetic clinical data for demo/training purposes."""
    rng = np.random.RandomState(random_state)

    data = {
        "age": rng.randint(25, 80, n_samples),
        "sex": rng.randint(0, 2, n_samples),
        "cp": rng.randint(0, 4, n_samples),
        "trestbps": rng.randint(90, 200, n_samples),
        "chol": rng.randint(150, 400, n_samples),
        "fbs": rng.randint(0, 2, n_samples),
        "restecg": rng.randint(0, 3, n_samples),
        "thalach": rng.randint(70, 200, n_samples),
        "exang": rng.randint(0, 2, n_samples),
        "oldpeak": np.round(rng.uniform(0, 6.2, n_samples), 1),
        "slope": rng.randint(0, 3, n_samples),
        "ca": rng.randint(0, 4, n_samples),
        "thal": rng.randint(1, 4, n_samples),
        "bmi": np.round(rng.uniform(17, 45, n_samples), 1),
        "spo2": np.round(rng.uniform(90, 100, n_samples), 1),
    }

    X = np.column_stack([data[k] for k in FEATURE_KEYS])

    # Rule-based labels (rough heuristic)
    risk_score = (
        (data["age"] > 55).astype(int) * 2 +
        (data["cp"] >= 2).astype(int) * 2 +
        (data["trestbps"] > 140).astype(int) +
        (data["chol"] > 240).astype(int) +
        (data["exang"] == 1).astype(int) * 2 +
        (data["oldpeak"] > 2).astype(int) * 2 +
        (data["ca"] > 1).astype(int) * 2 +
        (data["thal"] == 3).astype(int) * 2 +
        (data["spo2"] < 95).astype(int) * 2
    )

    y = np.zeros(n_samples, dtype=int)
    y[risk_score >= 5] = 1   # Moderate
    y[risk_score >= 9] = 2   # High

    return X, y
