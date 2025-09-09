import os, io, zipfile, json, tempfile, shutil, traceback
from typing import List, Tuple

import gradio as gr
import torch
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedShuffleSplit
from joblib import dump, load
from transformers import CLIPProcessor, CLIPModel

# ================== Config ==================
DEVICE = "cpu"                                  # free tier
MODEL_ID = "openai/clip-vit-base-patch32"       # small & OK on CPU
TOP_K = 3
TMP_DIR = tempfile.mkdtemp(prefix="hf_clip_ic_")

# ================== Load CLIP ==================
clip_model = CLIPModel.from_pretrained(MODEL_ID)
clip_processor = CLIPProcessor.from_pretrained(MODEL_ID)
clip_model.to(DEVICE).eval()

# ================== Utils ==================
def _humanize_exc() -> str:
    return "```\n" + traceback.format_exc() + "\n```"

def _read_file_bytes(f) -> bytes:
    """Accept gradio NamedString (path), file-like, dict{'data':..}, or raw bytes."""
    if f is None:
        return b""
    if isinstance(f, (bytes, bytearray)):
        return bytes(f)
    if isinstance(f, str) and os.path.exists(f):
        with open(f, "rb") as fh:
            return fh.read()
    name = getattr(f, "name", None)
    if isinstance(name, str) and os.path.exists(name):
        with open(name, "rb") as fh:
            return fh.read()
    if isinstance(f, dict) and "data" in f:
        d = f["data"]
        return d if isinstance(d, (bytes, bytearray)) else bytes(d)
    read = getattr(f, "read", None)
    if callable(read):
        return read()
    raise ValueError("Unsupported file input type for ZIP.")

def _flatten_if_single_top_folder(zf: zipfile.ZipFile):
    names = [n for n in zf.namelist() if not n.endswith("/")]
    if not names:
        return zf.infolist()
    top = set(n.split("/")[0] for n in names)
    # Either way we just extract all; this function exists for clarity
    return zf.infolist()

def extract_zip_to_dir(zip_bytes: bytes, out_dir: str) -> List[Tuple[str, str]]:
    """
    Accepts zips like:
      cats/*.jpg, dogs/*.jpg
    or:
      dataset/cats/*.jpg, dataset/dogs/*.jpg
    Returns list of (filepath, class_name).
    """
    paths = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        entries = _flatten_if_single_top_folder(z)
        z.extractall(out_dir, members=entries)
    for root, _, files in os.walk(out_dir):
        for f in files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            fp = os.path.join(root, f)
            label = os.path.basename(os.path.dirname(fp))
            paths.append((fp, label))
    return paths

@torch.no_grad()
def embed_images(paths, return_kept=False):
    """
    Compute CLIP embeddings, skipping unreadable images.
    Returns:
      embs [N_ok, D], and if return_kept=True also kept_idx (np.array of indices).
    """
    embs = []
    kept = []
    batch_imgs, batch_idx = [], []
    B = 16

    for i, p in enumerate(paths):
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        batch_imgs.append(img)
        batch_idx.append(i)

        if len(batch_imgs) == B:
            inputs = clip_processor(images=batch_imgs, return_tensors="pt")
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            feats = clip_model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            embs.append(feats.cpu().numpy())
            kept.extend(batch_idx)
            batch_imgs, batch_idx = [], []

    if batch_imgs:
        inputs = clip_processor(images=batch_imgs, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        feats = clip_model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        embs.append(feats.cpu().numpy())
        kept.extend(batch_idx)

    if not embs:
        d = clip_model.visual_projection.out_features
        arr = np.zeros((0, d), dtype=np.float32)
        return (arr, np.array([], dtype=int)) if return_kept else arr

    arr = np.concatenate(embs, axis=0)
    return (arr, np.array(kept, dtype=int)) if return_kept else arr

# ================== Core ==================
def train_from_zip(zip_file, test_split, C, max_iter, use_calibration):
    try:
        if zip_file is None:
            return "Please upload a ZIP dataset.", None, None, None

        work_dir = os.path.join(TMP_DIR, "dataset")
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir)
        os.makedirs(work_dir, exist_ok=True)

        data = _read_file_bytes(zip_file)
        items = extract_zip_to_dir(data, work_dir)
        if len(items) == 0:
            return ("No images found. The ZIP should contain class folders like "
                    "`cats/*.jpg` and `dogs/*.jpg`."), None, None, None

        paths, labels = zip(*items)
        classes = sorted(set(labels))
        if len(classes) < 2:
            return "Need at least 2 classes. Found: " + ", ".join(classes), None, None, None

        # Encode labels
        le = LabelEncoder()
        y = le.fit_transform(labels)

        # Safe stratified split for tiny datasets
        test_size = float(test_split)
        if test_size > 0:
            n_per_class = {c: sum(1 for lab in labels if lab == c) for c in classes}
            # If any class has only 1 sample, disable the test split
            if any(n < 2 for n in n_per_class.values()):
                test_size = 0.0

        if test_size > 0:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
            train_idx, test_idx = next(sss.split(np.zeros(len(y)), y))
        else:
            train_idx = np.arange(len(y))
            test_idx = np.array([], dtype=int)

        paths_train = [paths[i] for i in train_idx]
        y_train = np.asarray(y)[train_idx]
        paths_test = [paths[i] for i in test_idx]
        y_test = np.asarray(y)[test_idx]

        # ---- Embed TRAIN and keep only successful paths ----
        train_embs, kept_train = embed_images(paths_train, return_kept=True)
        if train_embs.shape[0] == 0:
            return "Failed to read/encode training images.", None, None, None
        paths_train = [paths_train[i] for i in kept_train]
        y_train = y_train[kept_train]

        # ---- Embed TEST (if any) ----
        if len(paths_test):
            test_embs, kept_test = embed_images(paths_test, return_kept=True)
            paths_test = [paths_test[i] for i in kept_test]
            y_test = y_test[kept_test]
        else:
            test_embs = np.zeros((0, train_embs.shape[1]))

        # Logistic regression head
        base = LogisticRegression(
            C=float(C), max_iter=int(max_iter),
            n_jobs=1, solver="lbfgs", multi_class="auto"
        )
        clf = base

        # Optional calibration (only if enough samples per class)
        if use_calibration:
            counts = np.bincount(y_train)
            min_count = int(counts.min()) if counts.size else 0
            if min_count >= 3:
                clf = CalibratedClassifierCV(base_estimator=base, cv=min(3, min_count))
            elif min_count >= 2:
                clf = CalibratedClassifierCV(base_estimator=base, cv=2)
            # else keep clf=base (too few samples)

        clf.fit(train_embs, y_train)

        # Evaluation
        report_txt = "No test split was used."
        if len(paths_test) and test_embs.shape[0] > 0:
            y_pred = clf.predict(test_embs)
            report_txt = classification_report(y_test, y_pred, target_names=list(le.classes_))

        # Save artifacts
        export_dir = os.path.join(TMP_DIR, "export")
        os.makedirs(export_dir, exist_ok=True)
        model_path = os.path.join(export_dir, "linear_clip_classifier.joblib")
        labels_path = os.path.join(export_dir, "labels.json")
        dump({"clf": clf}, model_path)
        with open(labels_path, "w") as f:
            json.dump({"classes": le.classes_.tolist()}, f)

        msg = f"✅ Trained on {len(paths_train)} images across {len(classes)} classes."
        if len(paths_test):
            msg += f" Test images: {len(paths_test)}."
        return msg, model_path, labels_path, report_txt

    except Exception:
        return "❌ Error during training:\n" + _humanize_exc(), None, None, None

def predict(img, model_blob, labels_blob):
    try:
        if img is None:
            return "Please upload an image.", None

        # Load artifacts from uploads or from last training
        if model_blob and labels_blob:
            model_path = getattr(model_blob, "name", model_blob)
            payload = load(model_path)
            classes = json.loads(labels_blob.read().decode("utf-8"))["classes"]
        else:
            model_path = os.path.join(TMP_DIR, "export", "linear_clip_classifier.joblib")
            labels_path = os.path.join(TMP_DIR, "export", "labels.json")
            if not (os.path.exists(model_path) and os.path.exists(labels_path)):
                return "No trained model yet. Train or provide .joblib and labels.json.", None
            payload = load(model_path)
            with open(labels_path) as f:
                classes = json.load(f)["classes"]

        clf = payload["clf"]

        # Embed input image
        img = img.convert("RGB")
        with torch.no_grad():
            inputs = clip_processor(images=[img], return_tensors="pt")
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            feats = clip_model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats_np = feats.cpu().numpy()

        # Predict probabilities
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(feats_np)[0]
        else:
            scores = clf.decision_function(feats_np)[0]
            exp = np.exp(scores - np.max(scores))
            probs = exp / exp.sum()

        # Top-K output
        top_idx = np.argsort(probs)[::-1][:TOP_K]
        labels = [classes[i] for i in top_idx]
        confs = [float(probs[i]) for i in top_idx]
        rows = "\n".join([f"{labels[i]} — {confs[i]:.3f}" for i in range(len(labels))])
        return rows, {"label": labels[0], "confidences": list(zip(labels, confs))}

    except Exception:
        return "❌ Error during prediction:\n" + _humanize_exc(), None

# ================== UI ==================
with gr.Blocks(title="Free Image Classifier (CLIP + Linear Head, CPU)") as demo:
    gr.Markdown(
        "## Rahul's Image Classifier\n"
        "To Train - In Train tab, upload a **ZIP** with folders per class (e.g., `cats/*.jpg`, `dogs/*.jpg`).\n\n"
        "To Predict - In Predict tab, upload a image of cat or dog."
    )

    with gr.Tab("Train"):
        with gr.Row():
            zip_in = gr.File(label=".zip dataset (folders per class)", file_types=[".zip"])
            test_split = gr.Slider(0.0, 0.5, value=0.2, step=0.05, label="Test split")
        with gr.Row():
            C = gr.Slider(0.01, 10.0, value=1.0, step=0.01, label="LogReg C")
            max_iter = gr.Slider(100, 2000, value=500, step=50, label="Max iter")
            use_cal = gr.Checkbox(label="Calibrate (auto if enough data)", value=False)
        train_btn = gr.Button("Train on ZIP", variant="primary")
        train_msg = gr.Markdown()
        report_box = gr.Textbox(label="Classification report", lines=12)
        model_file = gr.File(label="Download: classifier (.joblib)", interactive=False)
        labels_file = gr.File(label="Download: labels.json", interactive=False)

        train_btn.click(
            train_from_zip,
            inputs=[zip_in, test_split, C, max_iter, use_cal],
            outputs=[train_msg, model_file, labels_file, report_box]
        )

    with gr.Tab("Predict"):
        img_in = gr.Image(type="pil", label="Image to classify")
        with gr.Row():
            model_in = gr.File(label="Load classifier (.joblib) — optional")
            labels_in = gr.File(label="Load labels.json — optional")
        pred_btn = gr.Button("Predict", variant="primary")
        pred_text = gr.Textbox(label="Top predictions", lines=6)
        pred_json = gr.JSON(label="Raw predictions (top-1 + confidences)")

        pred_btn.click(predict, inputs=[img_in, model_in, labels_in], outputs=[pred_text, pred_json])

if __name__ == "__main__":
    demo.queue().launch()
