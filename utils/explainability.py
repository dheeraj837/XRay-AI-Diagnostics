"""
Explainability utilities:
- Grad-CAM overlay generation
- SHAP waterfall / bar plot generation
- All returns matplotlib figures for Streamlit display
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import cv2
import io
import torch
import shap


def overlay_gradcam(pil_image, gradcam_map, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap on the original X-ray image.

    Args:
        pil_image: Original PIL image
        gradcam_map: numpy array (H, W) with values in [0, 1]
        alpha: Blend factor (0=original, 1=heatmap)
        colormap: OpenCV colormap

    Returns:
        PIL Image with heatmap overlay
    """
    # Resize original image
    img_np = np.array(pil_image.convert("RGB").resize((224, 224)))

    # Resize heatmap to match image
    heatmap_resized = cv2.resize(gradcam_map, (224, 224))

    # Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = np.uint8(img_np * (1 - alpha) + heatmap_rgb * alpha)
    return Image.fromarray(overlay)


def plot_gradcam_figure(pil_image, gradcam_map, title="Grad-CAM Attention Map"):
    """
    Create a side-by-side figure: original X-ray | Grad-CAM overlay | heatmap.
    Returns matplotlib figure.
    """
    overlay = overlay_gradcam(pil_image, gradcam_map)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor("#0f1117")

    # Original
    axes[0].imshow(pil_image.convert("RGB").resize((224, 224)), cmap="gray")
    axes[0].set_title("Original X-Ray", color="white", fontsize=11, pad=8)
    axes[0].axis("off")

    # Overlay
    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM Overlay", color="white", fontsize=11, pad=8)
    axes[1].axis("off")

    # Pure heatmap with colorbar
    im = axes[2].imshow(
        cv2.resize(gradcam_map, (224, 224)),
        cmap="jet", vmin=0, vmax=1
    )
    axes[2].set_title("Attention Intensity", color="white", fontsize=11, pad=8)
    axes[2].axis("off")

    cbar = plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=8)
    cbar.set_label("Activation", color="white", fontsize=9)

    fig.suptitle(title, color="#00d4ff", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_prediction_bar(predictions, class_names, title="Disease Probability"):
    """
    Horizontal bar chart of class probabilities.
    Returns matplotlib figure.
    """
    # Sort by probability
    classes = [p[0] for p in predictions]
    probs = [p[1] for p in predictions]

    # Colors: highlight top prediction
    colors = ["#00d4ff" if i == 0 else "#1e3a5f" for i in range(len(classes))]

    fig, ax = plt.subplots(figsize=(8, max(3, len(classes) * 0.55)))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    bars = ax.barh(classes[::-1], probs[::-1], color=colors[::-1], height=0.6,
                   edgecolor="#1e3a5f", linewidth=0.5)

    # Value labels
    for bar, prob in zip(bars, probs[::-1]):
        ax.text(
            min(prob + 0.01, 0.95), bar.get_y() + bar.get_height() / 2,
            f"{prob:.1%}", va="center", ha="left", color="white", fontsize=9
        )

    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Probability", color="white", fontsize=10)
    ax.set_title(title, color="#00d4ff", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1e3a5f")
    ax.spines["bottom"].set_color("#1e3a5f")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")

    plt.tight_layout()
    return fig


def plot_shap_bar(shap_values, feature_names, feature_values, class_label="Predicted Class",
                  top_n=12):
    """
    SHAP bar chart showing feature contributions.
    Returns matplotlib figure.
    """
    if shap_values is None:
        return None

    sv = np.array(shap_values)
    fn = np.array(feature_names)
    fv = np.array(feature_values)

    # Pick top N by absolute value
    abs_sv = np.abs(sv)
    top_idx = np.argsort(abs_sv)[-top_n:][::-1]

    sv_top = sv[top_idx]
    fn_top = fn[top_idx]
    fv_top = fv[top_idx]

    colors = ["#ff4b4b" if v > 0 else "#00d4ff" for v in sv_top]

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    y_pos = np.arange(len(sv_top))
    labels = [f"{n}\n= {v:.1f}" for n, v in zip(fn_top, fv_top)]

    ax.barh(y_pos[::-1], sv_top, color=colors, height=0.65,
            edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels[::-1], fontsize=8.5, color="white")
    ax.axvline(0, color="#666", linewidth=0.8, linestyle="--")

    ax.set_xlabel("SHAP Value (impact on prediction)", color="white", fontsize=9)
    ax.set_title(f"Feature Importance — {class_label}", color="#00d4ff",
                 fontsize=11, fontweight="bold")
    ax.tick_params(colors="white", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1e3a5f")
    ax.spines["bottom"].set_color("#1e3a5f")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#ff4b4b", label="Increases risk"),
        Patch(facecolor="#00d4ff", label="Decreases risk"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", facecolor="#1e3a5f",
              edgecolor="none", labelcolor="white", fontsize=8)

    plt.tight_layout()
    return fig


def plot_risk_gauge(probability, label="Risk Level"):
    """
    Simple semicircular gauge chart for risk probability.
    Returns matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    # Background arc
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#1e3a5f", linewidth=18, solid_capstyle="round")

    # Value arc
    theta_val = np.linspace(np.pi, np.pi - np.pi * probability, 100)
    color = "#ff4b4b" if probability > 0.65 else ("#ffaa00" if probability > 0.35 else "#00d4ff")
    ax.plot(np.cos(theta_val), np.sin(theta_val), color=color,
            linewidth=18, solid_capstyle="round")

    # Needle
    angle = np.pi - np.pi * probability
    ax.annotate("", xy=(0.72 * np.cos(angle), 0.72 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2))

    # Center circle
    circle = plt.Circle((0, 0), 0.1, color="#0f1117", zorder=5)
    ax.add_patch(circle)

    # Labels
    ax.text(0, -0.25, f"{probability:.1%}", ha="center", va="center",
            color="white", fontsize=22, fontweight="bold")
    ax.text(0, -0.45, label, ha="center", va="center",
            color="#aaa", fontsize=9)
    ax.text(-1.05, -0.1, "LOW", ha="center", color="#00d4ff", fontsize=8)
    ax.text(1.05, -0.1, "HIGH", ha="center", color="#ff4b4b", fontsize=8)

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.6, 1.1)
    ax.axis("off")
    ax.set_title(label, color="#00d4ff", fontsize=10, pad=4, fontweight="bold")

    plt.tight_layout()
    return fig
