# XAI Streamlit App — CBAM-VGG16 Apple Leaf Disease

Streamlit frontend for the XAI evaluation notebook. Upload any leaf image,
get the model's prediction, all 10 XAI heatmaps, per-method entropy, and
optionally Deletion/Insertion faithfulness curves and a CBAM vs no-CBAM
comparison — all of which mirror the notebook's logic exactly.

## 1. Get the trained weights

Download `vgg16_cbam_apple.pth` (the file saved by Cell 7 of the notebook)
from your Google Drive and put it next to `app.py`. If you want to keep it
elsewhere, set the path in the sidebar after launching.

## 2. Install dependencies

A fresh virtualenv is strongly recommended:

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> If you have a CUDA GPU, install the matching PyTorch build from
> https://pytorch.org first, then `pip install -r requirements.txt`. CPU
> will work but Saliency/IntegratedGradients/SmoothGrad take ~15-30s per
> image on CPU.

## 3. Run

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501).

## 4. Use

1. In the sidebar, confirm the path to `vgg16_cbam_apple.pth`.
2. Upload a `.jpg`/`.png` leaf image.
3. Pick which XAI methods to compute (defaults to a fast subset).
4. Optionally enable:
   - **Deletion/Insertion curves** — single-image faithfulness scores
     (Contribution 1 in your paper). Takes ~10s per method.
   - **WITH CBAM vs WITHOUT CBAM** — heatmap + entropy comparison
     (Contribution 3). Only applies to GradCAM, GradCAM++,
     LRP_EpsilonPlus, LRP_Alpha2Beta1.
5. Optionally pick a different **target class** for the heatmaps if you
   want to see what evidence the model finds for, e.g., `rust` even when
   it predicts `scab`.

## What's shown per image

- Original image + predicted class + probability bar chart over all 4 classes
- Grid of heatmaps (overlaid on the image) for every selected method
- Entropy table (lower entropy = more focused explanation)
- Optional Deletion/Insertion AUC table + curve plot
- Optional WITH-CBAM vs WITHOUT-CBAM heatmap pairs + entropy delta table

## Notes

- Dataset-level outputs from the notebook (test-set confusion matrix,
  cross-method correlation matrix) are not shown — they only make sense
  computed across many images.
- The model definition in `app.py` is copied verbatim from the notebook
  so your saved `state_dict` loads with no key mismatches.
- First model load is cached by Streamlit via `@st.cache_resource`, so
  changing the uploaded image is fast after the first run.
