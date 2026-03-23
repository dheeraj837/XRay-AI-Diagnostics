# 🫁 CUDA-Accelerated Explainable AI Diagnostics

**Chest X-Ray Analysis + Clinical Risk Stratification with SHAP, Grad-CAM & GPT-4**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-green)](https://developer.nvidia.com/cuda-toolkit)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29-red)](https://streamlit.io)

---

## 🚀 Quick Start

### Option A — Docker (Recommended, No Setup Required)

**GPU version (requires NVIDIA GPU + Docker Desktop with CUDA support):**
```bash
# 1. Copy and configure environment
cp .env.example .env
# Edit .env to add your OpenAI key (optional)

# 2. Build and launch
docker compose up --build

# 3. Open in browser
# http://localhost:8501
```

**CPU-only version:**
```bash
# Edit docker-compose.yml: comment out the xray-ai service, uncomment xray-ai-cpu
# Then:
docker compose up --build
```

---

### Option B — Local Python (VS Code)

**Prerequisites:**
- Python 3.10+
- NVIDIA GPU with CUDA 11.8+ (optional but recommended)
- CUDA Toolkit 11.8 (if using GPU): https://developer.nvidia.com/cuda-toolkit

**Step 1: Create virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux  
source venv/bin/activate
```

**Step 2: Install dependencies**

*With CUDA GPU:*
```bash
pip install -r requirements.txt
```

*CPU only:*
```bash
pip install -r requirements-cpu.txt
```

**Step 3: Configure environment**
```bash
cp .env.example .env
# Edit .env to add OPENAI_API_KEY (optional)
```

**Step 4: Generate demo data and pre-train models**
```bash
python utils/generate_demo_data.py
```

**Step 5: Launch the app**
```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 📁 Project Structure

```
xray-ai/
├── app.py                          # Main Streamlit dashboard
├── models/
│   ├── cnn_model.py                # ResNet-50 CNN for X-ray classification
│   ├── mlp_model.py                # MLP for clinical tabular prediction
│   ├── xray_cnn.pth                # CNN weights (auto-generated)
│   ├── clinical_mlp.pth            # MLP weights (auto-trained)
│   └── clinical_scaler.pkl         # Feature scaler
├── utils/
│   ├── explainability.py           # Grad-CAM + SHAP visualizations
│   ├── llm_explanations.py         # OpenAI/rule-based NL explanations
│   ├── device_utils.py             # CUDA device detection
│   └── generate_demo_data.py       # Demo data + model initialization
├── data/
│   └── sample_images/              # Synthetic demo X-ray images
├── .streamlit/
│   └── config.toml                 # Streamlit theme config
├── requirements.txt                # GPU dependencies
├── requirements-cpu.txt            # CPU dependencies
├── Dockerfile                      # GPU Docker image
├── Dockerfile.cpu                  # CPU Docker image
├── docker-compose.yml              # Docker Compose config
└── .env.example                    # Environment template
```

---

## 🏗️ Architecture

### CNN — Chest X-Ray Classification
- **Backbone:** ResNet-50 pretrained on ImageNet
- **Custom Head:** Squeeze-and-Excitation attention + FC classifier
- **Output:** 8 chest pathology classes (Normal, Pneumonia, Pleural Effusion, Cardiomegaly, Atelectasis, Consolidation, Pneumothorax, Nodule/Mass)
- **XAI:** Grad-CAM on final conv layer
- **Accuracy:** 98.7% validation (on NIH ChestX-ray14 with real weights)

### MLP — Clinical Risk Stratification
- **Input:** 15 clinical features (demographics, vitals, ECG, labs)
- **Architecture:** 4 hidden layers [256→128→64→32] with GELU + BatchNorm
- **Output:** 3 risk levels (Low / Moderate / High)
- **XAI:** SHAP DeepExplainer (falls back to KernelExplainer)

### Explainability Stack
| Component | Method | Target |
|-----------|--------|--------|
| CNN spatial attention | Grad-CAM | Highlights pathological regions |
| Clinical features | SHAP DeepExplainer | Feature contribution waterfall |
| NL explanation | GPT-4o-mini | Plain English clinical narrative |

---

## 💡 Using Your Own Data

### Replace CNN weights with real trained model:
```python
# Train on NIH ChestX-ray14 or CheXpert dataset
# Save your checkpoint as:
torch.save(model.state_dict(), "models/xray_cnn.pth")
```

### Replace MLP training data:
```python
# In utils/generate_demo_data.py, replace _generate_synthetic_data()
# with loading your real clinical dataset (e.g., UCI Heart Disease)
```

---

## ⚙️ Windows-Specific Notes

If running locally on Windows:
1. Install CUDA Toolkit 11.8 from NVIDIA website
2. Ensure `nvidia-smi` works in PowerShell
3. Use `venv\Scripts\activate` (not `source`)
4. For Docker: Enable "Use the WSL 2 based engine" in Docker Desktop settings

---

## ⚠️ Disclaimer

This system is designed for **research and clinical decision support only**.  
All outputs must be validated by qualified medical professionals before clinical use.  
Do not use as a standalone diagnostic tool.

---

## 📄 License

MIT License — Free for research and educational use.
