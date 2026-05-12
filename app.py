"""
Streamlit frontend for XAI Evaluation on CBAM-VGG16 — Apple Leaf Disease

Upload a leaf image → get prediction + all XAI heatmaps + (optional)
single-image faithfulness curves and CBAM-vs-no-CBAM comparison.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as transforms

# XAI libraries
from captum.attr import (
    Saliency, IntegratedGradients, GuidedBackprop, NoiseTunnel,
)
from zennit.composites import (
    EpsilonPlus, EpsilonPlusFlat,
    EpsilonAlpha2Beta1Flat, EpsilonGammaBox,
)
from zennit.attribution import Gradient as ZennitGradient
from zennit.canonizers import SequentialMergeBatchNorm
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════
CLASS_NAMES = ["healthy", "multiple_diseases", "rust", "scab"]
NUM_CLASSES = len(CLASS_NAMES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_WEIGHTS_PATH = "vgg16_cbam_apple.pth"

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

ALL_METHODS = [
    "GradCAM", "GradCAM++",
    "Saliency", "IntegratedGradients", "SmoothGrad", "GuidedBackprop",
    "LRP_EpsilonPlus", "LRP_EpsilonPlusFlat",
    "LRP_Alpha2Beta1", "LRP_EpsilonGammaBox",
]


# ════════════════════════════════════════════════════════════════════
# MODEL DEFINITION (verbatim from notebook so state_dict loads cleanly)
# ════════════════════════════════════════════════════════════════════
class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


def logsumexp_2d(t):
    f = t.view(t.size(0), t.size(1), -1)
    s, _ = torch.max(f, dim=2, keepdim=True)
    return s + (f - s).exp().sum(dim=2, keepdim=True).log()


class BasicConv(nn.Module):
    def __init__(self, in_p, out_p, ks, stride=1, padding=0,
                 relu=True, bn=True, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_p, out_p, ks, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_p, eps=1e-5, momentum=0.01) if bn else None
        self.relu = nn.ReLU(inplace=False) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.relu:
            x = self.relu(x)
        return x


class ChannelGate(nn.Module):
    def __init__(self, ch, r=16, pool_types=("avg", "max")):
        super().__init__()
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(ch, ch // r),
            nn.ReLU(inplace=False),
            nn.Linear(ch // r, ch),
        )
        self.pool_types = pool_types

    def forward(self, x):
        s = None
        for p in self.pool_types:
            if p == "avg":
                pool = F.avg_pool2d(x, x.shape[2:])
            elif p == "max":
                pool = F.max_pool2d(x, x.shape[2:])
            else:
                pool = logsumexp_2d(x)
            a = self.mlp(pool)
            s = a if s is None else s + a
        scale = torch.sigmoid(s).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat([torch.max(x, 1, keepdim=True)[0],
                          torch.mean(x, 1, keepdim=True)], dim=1)


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, 7, padding=3, relu=False)

    def forward(self, x):
        return x * torch.sigmoid(self.spatial(self.compress(x)))


class CBAM(nn.Module):
    def __init__(self, ch, r=16, no_spatial=False):
        super().__init__()
        self.cg = ChannelGate(ch, r)
        self.sg = None if no_spatial else SpatialGate()

    def forward(self, x):
        x = self.cg(x)
        if self.sg:
            x = self.sg(x)
        return x


class VGG16_CBAM(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        v = tv_models.vgg16(weights=None)  # weights come from your state_dict
        self.stage1 = nn.Sequential(*v.features[:5])
        self.stage2 = nn.Sequential(*v.features[5:10])
        self.stage3 = nn.Sequential(*v.features[10:17])
        self.stage4 = nn.Sequential(*v.features[17:24])
        self.stage5 = nn.Sequential(*v.features[24:31])
        self.cbam1 = CBAM(64)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(256)
        self.cbam4 = CBAM(512)
        self.cbam5 = CBAM(512)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096), nn.ReLU(inplace=False), nn.Dropout(),
            nn.Linear(4096, 4096),        nn.ReLU(inplace=False), nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x, explain=False):
        x = self.stage1(x); x = x if explain else self.cbam1(x)
        x = self.stage2(x); x = x if explain else self.cbam2(x)
        x = self.stage3(x); x = x if explain else self.cbam3(x)
        x = self.stage4(x); x = x if explain else self.cbam4(x)
        x = self.stage5(x); x = x if explain else self.cbam5(x)
        return self.classifier(torch.flatten(x, 1))


class ExplainWrapper(nn.Module):
    """Bypasses CBAM — used by Captum / Zennit."""
    def __init__(self, m):
        super().__init__()
        self.model = m

    def forward(self, x):
        return self.model(x, explain=True)


# ════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════
def _resolve_weights_path(weights_path: str) -> str:
    """Return a usable path to weights file.

    Order of attempts:
    1. Use the local path if it exists.
    2. Download from Hugging Face Hub if HF_REPO_ID is configured
       (via st.secrets on Streamlit Cloud, or env var locally).
    3. Fall through and let load_model produce a clean FileNotFoundError.
    """
    if os.path.isfile(weights_path):
        return weights_path

    def _get(key, default=None):
        try:
            return st.secrets[key]
        except Exception:
            return os.environ.get(key, default)

    hf_repo = _get("HF_REPO_ID")
    if not hf_repo:
        return weights_path  # let the validator in load_model handle it

    hf_filename = _get("HF_FILENAME", "vgg16_cbam_apple.pth")
    hf_token = _get("HF_TOKEN")  # only needed for private repos

    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        repo_id=hf_repo,
        filename=hf_filename,
        token=hf_token,
    )


@st.cache_resource(show_spinner="Loading CBAM-VGG16 model …")
def load_model(weights_path: str):
    # Try local first, then Hugging Face Hub
    weights_path = _resolve_weights_path(weights_path)

    # Friendly diagnostics before we try torch.load — its errors are cryptic.
    if os.path.isdir(weights_path):
        raise IsADirectoryError(
            f"'{weights_path}' is a folder, not a file. A .pth file is a "
            "ZIP archive; if Windows extracted it on download, delete the "
            "extracted folder and re-download the original .pth file from "
            "Drive (right-click → Download, do NOT open with WinRAR/7-Zip)."
        )
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"'{weights_path}' does not exist. Either place the .pth file "
            "next to app.py, or configure HF_REPO_ID in Streamlit secrets "
            "to download it from Hugging Face Hub."
        )
    size_mb = os.path.getsize(weights_path) / (1024 * 1024)
    if size_mb < 50:
        raise ValueError(
            f"'{weights_path}' is only {size_mb:.1f} MB — VGG16-CBAM weights "
            "should be ~500 MB. The file looks truncated or partial."
        )

    m = VGG16_CBAM(num_classes=NUM_CLASSES)
    state = torch.load(weights_path, map_location=DEVICE)
    m.load_state_dict(state)
    m.to(DEVICE).eval()
    em = ExplainWrapper(m).to(DEVICE).eval()
    return m, em


def normalize_map(h: np.ndarray) -> np.ndarray:
    h = np.abs(h)
    mn, mx = h.min(), h.max()
    return (h - mn) / (mx - mn + 1e-8)


def denormalize_image_tensor(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def overlay_heatmap(img_np: np.ndarray, hmap: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((hmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB) / 255.0
    return np.clip((1 - alpha) * img_np + alpha * heat, 0, 1)


def heatmap_entropy(h: np.ndarray) -> float:
    h = h.flatten()
    h = h / (h.sum() + 1e-8)
    return float(-(h * np.log(h + 1e-9)).sum())


def get_heatmap(method_name: str,
                model: nn.Module,
                explain_model: nn.Module,
                img_tensor: torch.Tensor,
                target_class: int) -> np.ndarray:
    """Returns a normalized (224, 224) heatmap for the given XAI method."""
    target_layer = model.stage5[-1]
    canonizers = [SequentialMergeBatchNorm()]

    # ── GradCAM family ─────────────────────────────────────────────
    if method_name == "GradCAM":
        cam = GradCAM(model=model, target_layers=[target_layer])
        h = cam(img_tensor, [ClassifierOutputTarget(target_class)])[0]
        return normalize_map(h)

    if method_name == "GradCAM++":
        cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])
        h = cam(img_tensor, [ClassifierOutputTarget(target_class)])[0]
        return normalize_map(h)

    # ── Captum gradient-based methods ──────────────────────────────
    # internal_batch_size / nt_samples_batch_size prevent peak-memory blowups
    # on CPU by processing the noise / interpolation samples in chunks
    # instead of one massive batch.
    captum_map = {
        "Saliency": lambda: Saliency(explain_model).attribute(
            img_tensor, target=target_class),
        "IntegratedGradients": lambda: IntegratedGradients(explain_model).attribute(
            img_tensor, target=target_class,
            n_steps=50, internal_batch_size=8),
        "SmoothGrad": lambda: NoiseTunnel(Saliency(explain_model)).attribute(
            img_tensor, target=target_class,
            nt_type="smoothgrad", nt_samples=20,
            nt_samples_batch_size=4),
        "GuidedBackprop": lambda: GuidedBackprop(explain_model).attribute(
            img_tensor, target=target_class),
    }
    if method_name in captum_map:
        attr = captum_map[method_name]().squeeze().detach().cpu().numpy()
        h = np.sum(np.abs(attr), axis=0)
        h = cv2.resize(h, (224, 224))
        return normalize_map(h)

    # ── LRP via Zennit ────────────────────────────────────────────
    lrp_map = {
        "LRP_EpsilonPlus":     EpsilonPlus(canonizers=canonizers),
        "LRP_EpsilonPlusFlat": EpsilonPlusFlat(canonizers=canonizers),
        "LRP_Alpha2Beta1":     EpsilonAlpha2Beta1Flat(canonizers=canonizers),
        "LRP_EpsilonGammaBox": EpsilonGammaBox(low=-3., high=3.,
                                               canonizers=canonizers),
    }
    if method_name in lrp_map:
        one_hot = torch.zeros(1, NUM_CLASSES).to(DEVICE)
        one_hot[0, target_class] = 1.0
        with ZennitGradient(explain_model, lrp_map[method_name]) as att:
            _, rel = att(img_tensor, one_hot)
        attr = rel.squeeze().detach().cpu().numpy()
        h = np.sum(np.abs(attr), axis=0)
        return normalize_map(h)

    raise ValueError(f"Unknown method: {method_name}")


def deletion_insertion_curve(model: nn.Module,
                             img_tensor: torch.Tensor,
                             heatmap: np.ndarray,
                             target_class: int,
                             steps: int = 20
                             ) -> Tuple[float, float, list, list]:
    model.eval()
    heatmap = np.ascontiguousarray(heatmap, dtype=np.float32)
    flat_idx = np.ascontiguousarray(
        np.argsort(heatmap.flatten())[::-1], dtype=np.int64)
    n_pixels = flat_idx.size

    img_np = img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_np = np.ascontiguousarray(img_np, dtype=np.float32)
    blurred_np = cv2.GaussianBlur(img_np, (51, 51), 0)
    blurred = torch.from_numpy(
        np.ascontiguousarray(blurred_np, dtype=np.float32)
    ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    del_scores, ins_scores = [], []
    for step in range(steps + 1):
        k = int(n_pixels * step / steps)
        del_img = img_tensor.clone()
        ins_img = blurred.clone()
        if k > 0:
            del_img.reshape(1, 3, -1)[:, :, flat_idx[:k]] = 0.0
            ins_img.reshape(1, 3, -1)[:, :, flat_idx[:k]] = \
                img_tensor.reshape(1, 3, -1)[:, :, flat_idx[:k]]
        with torch.no_grad():
            del_scores.append(
                torch.softmax(model(del_img), 1)[0, target_class].item())
            ins_scores.append(
                torch.softmax(model(ins_img), 1)[0, target_class].item())

    del_auc = float(np.trapezoid(del_scores)) / steps
    ins_auc = float(np.trapezoid(ins_scores)) / steps
    return del_auc, ins_auc, del_scores, ins_scores


# ════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="XAI — Apple Leaf Disease",
    page_icon="🍎",
    layout="wide",
)

st.title("🍎 XAI Evaluation — CBAM-VGG16 · Apple Leaf Disease")
st.caption(
    f"Device: **{DEVICE}** &nbsp;·&nbsp; "
    f"Classes: {', '.join(f'`{c}`' for c in CLASS_NAMES)}"
)

# ────────────  SIDEBAR  ────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    weights_path = st.text_input(
        "Model weights (.pth)",
        value=DEFAULT_WEIGHTS_PATH,
        help="Path to the trained vgg16_cbam_apple.pth file",
    )
    uploaded = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
    )

    st.divider()
    st.subheader("XAI methods")
    selected_methods = st.multiselect(
        "Methods to compute",
        options=ALL_METHODS,
        default=["GradCAM", "GradCAM++", "Saliency",
                 "IntegratedGradients", "LRP_EpsilonPlus"],
    )

    st.divider()
    st.subheader("Optional analyses")
    run_faithfulness = st.checkbox(
        "Deletion / Insertion curves (slow)",
        value=False,
        help="Faithfulness scores for this single image (Contribution 1).",
    )
    run_cbam_compare = st.checkbox(
        "WITH CBAM vs WITHOUT CBAM",
        value=False,
        help="Entropy + heatmap comparison (Contribution 3).",
    )

    target_choice = st.radio(
        "Heatmap target class",
        options=["Predicted class", *CLASS_NAMES],
    )

# ────────────  GUARDS  ────────────
if uploaded is None:
    st.info("⬅️ Upload an image from the sidebar to begin.")
    st.stop()

# Note: we don't check os.path.exists(weights_path) here, because load_model
# will fall back to downloading from Hugging Face Hub if the local file is
# missing. Its own validation produces a clear error if HF isn't configured.

# ────────────  LOAD MODEL  ────────────
try:
    model, explain_model = load_model(weights_path)
except Exception as e:
    st.error("Failed to load model:")
    st.exception(e)
    st.stop()

# ────────────  PREPROCESS  ────────────
pil_img = Image.open(uploaded).convert("RGB")
img_tensor = IMG_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
display_img = denormalize_image_tensor(img_tensor.squeeze(0))

with torch.no_grad():
    logits = model(img_tensor)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
pred_idx = int(np.argmax(probs))

# ────────────  PREDICTION SECTION  ────────────
col_l, col_r = st.columns([1, 1.3])
with col_l:
    st.subheader("📷 Input image")
    st.image(pil_img, width='stretch')

with col_r:
    st.subheader("🔮 Prediction")
    st.markdown(f"### `{CLASS_NAMES[pred_idx]}`")
    st.metric("Confidence", f"{probs[pred_idx] * 100:.2f}%")

    prob_df = pd.DataFrame({
        "class": CLASS_NAMES,
        "probability": probs,
    }).sort_values("probability", ascending=False)
    st.bar_chart(prob_df.set_index("class"))
    st.dataframe(
        prob_df.style.format({"probability": "{:.4f}"}),
        hide_index=True, width='stretch',
    )

# Resolve target class for heatmaps
target_class = (pred_idx if target_choice == "Predicted class"
                else CLASS_NAMES.index(target_choice))
st.caption(f"Heatmaps explain class: **`{CLASS_NAMES[target_class]}`**")

# ────────────  HEATMAP GRID  ────────────
if not selected_methods:
    st.info("Select at least one XAI method in the sidebar.")
    st.stop()

st.divider()
st.subheader("🔥 XAI heatmaps")

heatmaps: Dict[str, np.ndarray] = {}
errors: Dict[str, str] = {}
progress = st.progress(0.0, text="Computing heatmaps…")
for i, m in enumerate(selected_methods):
    try:
        heatmaps[m] = get_heatmap(m, model, explain_model,
                                  img_tensor, target_class)
    except Exception as e:
        errors[m] = str(e)
    progress.progress(
        (i + 1) / len(selected_methods),
        text=f"Computing {m} … ({i + 1}/{len(selected_methods)})",
    )
progress.empty()

if errors:
    with st.expander("⚠️ Methods that failed"):
        for m, e in errors.items():
            st.write(f"- **{m}** — {e}")

# 3-column grid
cols_per_row = 3
method_keys = list(heatmaps.keys())
for i in range(0, len(method_keys), cols_per_row):
    row = st.columns(cols_per_row)
    for j, m in enumerate(method_keys[i:i + cols_per_row]):
        with row[j]:
            ov = overlay_heatmap(display_img, heatmaps[m])
            st.image(
                ov,
                caption=f"{m}  ·  entropy={heatmap_entropy(heatmaps[m]):.3f}",
                width='stretch',
            )

# Entropy table
st.subheader("📊 Heatmap entropy (lower = more focused)")
ent_df = pd.DataFrame({
    "method": list(heatmaps.keys()),
    "entropy": [heatmap_entropy(h) for h in heatmaps.values()],
}).sort_values("entropy")
st.dataframe(
    ent_df.style.format({"entropy": "{:.4f}"}),
    hide_index=True, width='stretch',
)

# ────────────  FAITHFULNESS (single image)  ────────────
if run_faithfulness:
    st.divider()
    st.subheader("📉 Deletion / Insertion curves (this image)")
    st.caption(
        "**Deletion** — mask top-k% pixels, lower curve = better. "
        "**Insertion** — reveal top-k% from blur, higher curve = better."
    )
    prog2 = st.progress(0.0, text="Computing faithfulness…")
    del_aucs, ins_aucs, del_curves, ins_curves = {}, {}, {}, {}

    for i, m in enumerate(heatmaps):
        try:
            d, ins, dc, ic = deletion_insertion_curve(
                model, img_tensor, heatmaps[m], target_class, steps=20)
            del_aucs[m], ins_aucs[m] = d, ins
            del_curves[m], ins_curves[m] = dc, ic
        except Exception as e:
            st.warning(f"{m} failed: {e}")
        prog2.progress((i + 1) / len(heatmaps), text=f"{m} …")
    prog2.empty()

    if del_curves:
        x_axis = np.linspace(0, 1, 21)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        colors = plt.cm.tab10(np.linspace(0, 1, len(del_curves)))
        for (m, c), col in zip(del_curves.items(), colors):
            axes[0].plot(x_axis, c, label=m, color=col, linewidth=2)
            axes[1].plot(x_axis, ins_curves[m], label=m, color=col, linewidth=2)
        for ax, title in zip(
            axes,
            ["Deletion (lower AUC = better)",
             "Insertion (higher AUC = better)"],
        ):
            ax.set_xlabel("Fraction of pixels")
            ax.set_ylabel(f"P({CLASS_NAMES[target_class]})")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)

        auc_df = pd.DataFrame({
            "method": list(del_aucs.keys()),
            "Deletion AUC ↓": list(del_aucs.values()),
            "Insertion AUC ↑": list(ins_aucs.values()),
        }).sort_values("Deletion AUC ↓")
        st.dataframe(
            auc_df.style.format({
                "Deletion AUC ↓": "{:.4f}",
                "Insertion AUC ↑": "{:.4f}",
            }),
            hide_index=True, width='stretch',
        )

# ────────────  CBAM vs NO-CBAM  ────────────
if run_cbam_compare:
    st.divider()
    st.subheader("🧩 WITH CBAM vs WITHOUT CBAM")
    st.caption(
        "Entropy comparison of heatmaps when CBAM is active vs bypassed. "
        "Lower entropy = more focused explanation."
    )

    compare_methods = [m for m in heatmaps
                       if m in ("GradCAM", "GradCAM++",
                                "LRP_EpsilonPlus", "LRP_Alpha2Beta1")]
    if not compare_methods:
        st.info(
            "Include GradCAM, GradCAM++, LRP_EpsilonPlus, or LRP_Alpha2Beta1 "
            "in the selected methods to enable this view."
        )
    else:
        with torch.no_grad():
            pred_no_cbam = int(model(img_tensor, explain=True).argmax(1).item())
        st.caption(
            f"Prediction without CBAM: **`{CLASS_NAMES[pred_no_cbam]}`**"
        )

        rows = []
        cmp_cols = st.columns(len(compare_methods))
        for col, m in zip(cmp_cols, compare_methods):
            with col:
                st.markdown(f"**{m}**")
                # WITH CBAM (already in heatmaps dict, computed against pred_idx
                # or selected target; for a clean comparison we recompute against
                # the with-CBAM prediction to be consistent across both halves):
                h_with = get_heatmap(m, model, explain_model,
                                     img_tensor, pred_idx)
                h_no = get_heatmap(m, model, explain_model,
                                   img_tensor, pred_no_cbam)
                st.image(overlay_heatmap(display_img, h_with),
                         caption="WITH CBAM", width='stretch')
                st.image(overlay_heatmap(display_img, h_no),
                         caption="NO CBAM", width='stretch')
                rows.append({
                    "method": m,
                    "entropy WITH CBAM": heatmap_entropy(h_with),
                    "entropy WITHOUT CBAM": heatmap_entropy(h_no),
                })

        cmp_df = pd.DataFrame(rows)
        cmp_df["Δ (without − with)"] = (
            cmp_df["entropy WITHOUT CBAM"] - cmp_df["entropy WITH CBAM"]
        )
        st.dataframe(
            cmp_df.style.format({c: "{:.4f}" for c in cmp_df.columns
                                 if c != "method"}),
            hide_index=True, width='stretch',
        )

st.divider()
st.caption(
    "Built on top of your CBAM-VGG16 XAI Evaluation notebook. "
    "All XAI methods and faithfulness logic mirror the notebook exactly."
)
