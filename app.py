"""
Web UI for the construction site hard-hat detector.

Upload a photo (or pick one of the sample validation images), run the
fine-tuned YOLOv8 model, and see the original vs. annotated image side by
side, a detections table, and a helmet-compliance summary.

Usage:
    streamlit run app.py
"""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).parent
SAMPLE_DIRS = [REPO_ROOT / "dataset_ppe" / "images" / "val", REPO_ROOT / "dataset" / "images" / "val"]

# Some class sets mark "missing PPE" with a NO- prefix (e.g. NO-Hardhat);
# others use an unrelated name for the same idea (e.g. the hard-hat-only
# dataset uses "head" to mean "no helmet"). This lets both work.
PAIR_OVERRIDES = {"helmet": "head"}

st.set_page_config(page_title="Site Safety Monitor", page_icon="🦺", layout="wide")

CUSTOM_CSS = """
<style>
:root {
    --hazard-yellow: #FFC300;
    --hazard-black: #161616;
}

.hazard-stripe {
    height: 10px;
    width: 100%;
    background: repeating-linear-gradient(
        45deg,
        var(--hazard-yellow),
        var(--hazard-yellow) 20px,
        var(--hazard-black) 20px,
        var(--hazard-black) 40px
    );
    border-radius: 2px;
    margin: 0.25rem 0 1.5rem 0;
}

.site-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.1rem;
}

.site-header .badge {
    font-size: 2.2rem;
    line-height: 1;
}

.site-header h1 {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--hazard-yellow);
    margin: 0;
}

.site-subtitle {
    color: #C9C9C9;
    letter-spacing: 0.03em;
    margin-bottom: 0.5rem;
}

section[data-testid="stSidebar"] {
    border-right: 3px solid var(--hazard-yellow);
}

section[data-testid="stSidebar"] h2 {
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--hazard-yellow);
}

h2, h3 {
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 2px solid var(--hazard-yellow);
    padding-bottom: 0.3rem;
}

div[data-testid="stMetric"] {
    background-color: #1E1E1E;
    border: 1px solid #3a3a3a;
    border-left: 4px solid var(--hazard-yellow);
    border-radius: 6px;
    padding: 0.75rem 1rem;
}

div[data-testid="stMetricLabel"] {
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-size: 0.75rem;
}

.status-banner {
    padding: 0.9rem 1.2rem;
    border-radius: 6px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0.5rem 0 1.25rem 0;
    border: 2px solid;
}

.status-ok {
    background-color: rgba(46, 160, 67, 0.15);
    border-color: #2ea043;
    color: #4fd671;
}

.status-warn {
    background-color: rgba(230, 57, 70, 0.18);
    border-color: #e63946;
    color: #ff6b74;
}

.status-neutral {
    background-color: rgba(255, 195, 0, 0.1);
    border-color: var(--hazard-yellow);
    color: var(--hazard-yellow);
}

div[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed var(--hazard-yellow) !important;
    border-radius: 6px;
}

.stButton > button {
    background-color: var(--hazard-yellow);
    color: #161616;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    border: none;
}

footer {visibility: hidden;}
</style>
"""


@st.cache_resource(show_spinner="Loading model...")
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def find_weights() -> list[Path]:
    return sorted(REPO_ROOT.glob("runs/**/weights/best.pt"))


def run_detection(model: YOLO, image: Image.Image, conf: float):
    results = model.predict(np.array(image), conf=conf, verbose=False)
    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    rows = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        rows.append(
            {
                "class": result.names[cls_id],
                "confidence": round(float(box.conf[0]), 3),
                "bbox (x1, y1, x2, y2)": [round(v, 1) for v in box.xyxy[0].tolist()],
            }
        )
    return annotated_rgb, rows


def render_header():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown('<div class="hazard-stripe"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="site-header"><span class="badge">🦺</span><h1>Site Safety Monitor</h1></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="site-subtitle">PPE Compliance Detection &middot; Hard Hat Zone &middot; YOLOv8</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="hazard-stripe"></div>', unsafe_allow_html=True)


def find_compliance_pairs(class_names: list[str]) -> list[tuple[str, str]]:
    """Pair each PPE-present class with its PPE-missing counterpart, e.g.
    ("Hardhat", "NO-Hardhat") or ("helmet", "head"), based on whatever
    classes the loaded model actually has."""
    names_set = set(class_names)
    pairs = []
    for name in class_names:
        if name.startswith("NO-"):
            continue
        negative = PAIR_OVERRIDES.get(name, f"NO-{name}")
        if negative in names_set:
            pairs.append((name, negative))
    return pairs


def render_status_banner(pairs: list[tuple[str, str]], counts: Counter):
    violations = [(neg, counts[neg]) for _, neg in pairs if counts[neg] > 0]
    any_positive = any(counts[pos] > 0 for pos, _ in pairs)

    if not violations and not any_positive:
        st.markdown(
            '<div class="status-banner status-neutral">⚠ No PPE-relevant detections at this confidence threshold</div>',
            unsafe_allow_html=True,
        )
    elif not violations:
        st.markdown(
            '<div class="status-banner status-ok">✓ Site compliant — all required PPE detected</div>',
            unsafe_allow_html=True,
        )
    else:
        detail = ", ".join(f"{count} {name}" for name, count in violations)
        st.markdown(
            f'<div class="status-banner status-warn">✗ Violation detected — {detail}</div>',
            unsafe_allow_html=True,
        )


def run_live_camera(model: YOLO, conf: float, pairs: list[tuple[str, str]], infer_size: int):
    cam_index = st.number_input("Camera index", min_value=0, max_value=4, value=0, step=1)
    running = st.checkbox("Start live feed", key="live_feed_running")

    frame_slot = st.empty()
    status_slot = st.empty()
    metrics_slot = st.empty()

    if not running:
        frame_slot.info("Check \"Start live feed\" to turn on the camera.")
        return

    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        st.error(f"Could not open camera index {cam_index}. Is it in use by another app?")
        return

    try:
        while running:
            ok, frame_bgr = cap.read()
            if not ok:
                st.error("Failed to read a frame from the camera.")
                break

            results = model.predict(frame_bgr, conf=conf, imgsz=infer_size, verbose=False)
            result = results[0]
            annotated_rgb = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
            frame_slot.image(annotated_rgb, channels="RGB", width="stretch")

            counts = Counter(result.names[int(b.cls[0])] for b in result.boxes)
            with status_slot.container():
                render_status_banner(pairs, counts)

            if pairs:
                with metrics_slot.container():
                    cols = st.columns(len(pairs))
                    for col, (pos, neg) in zip(cols, pairs):
                        seen = counts[pos] + counts[neg]
                        compliance = (counts[pos] / seen * 100) if seen else None
                        col.metric(f"{pos} compliance", f"{compliance:.0f}%" if compliance is not None else "—", f"{counts[pos]} ok / {counts[neg]} missing")
    finally:
        cap.release()


def main():
    render_header()

    weights_options = find_weights()

    with st.sidebar:
        st.header("Settings")

        if not weights_options:
            st.error("No trained weights found under runs/**/weights/best.pt. Train a model first with train_detector.py.")
            st.stop()

        weights_labels = [str(w.relative_to(REPO_ROOT)) for w in weights_options]
        selected_label = st.selectbox("Model weights", weights_labels, index=len(weights_labels) - 1)
        weights_path = str(REPO_ROOT / selected_label)

        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        live_infer_size = st.select_slider("Live feed inference size", options=[256, 320, 416, 640], value=320, help="Smaller = faster (higher FPS) but less accurate. Only affects the live camera mode.")

    model = load_model(weights_path)
    class_names = list(model.names.values())
    pairs = find_compliance_pairs(class_names)

    with st.sidebar:
        st.divider()
        st.caption("Classes: " + ", ".join(f"**{n}**" for n in class_names))
        if pairs:
            st.caption("Compliance pairs auto-detected: " + ", ".join(f"{p} / {n}" for p, n in pairs))

    st.subheader("1. Choose an image source")
    sample_dir = next((d for d in SAMPLE_DIRS if d.exists()), None)
    source = st.radio("Image source", ["Upload", "Sample from dataset", "Live camera"], horizontal=True)

    if source == "Live camera":
        st.subheader("2. Live feed")
        st.caption("Uses the webcam of the machine running this app (local only — won't work if the app is accessed remotely).")
        run_live_camera(model, conf, pairs, live_infer_size)
        return

    image = None
    if source == "Upload":
        uploaded = st.file_uploader("Upload a construction site photo", type=["png", "jpg", "jpeg"])
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
    else:
        if sample_dir is not None:
            sample_files = sorted(sample_dir.glob("*.[jp][pn]g"))[:200]
            if sample_files:
                sample_labels = [f.name for f in sample_files]
                chosen = st.selectbox("Pick a sample image", sample_labels)
                image = Image.open(sample_dir / chosen).convert("RGB")
            else:
                st.warning(f"No sample images found in {sample_dir}.")
        else:
            st.warning("No sample dataset found. Run a prepare_*.py script first, or switch to Upload.")

    if image is None:
        st.info("Upload an image or pick a sample to run detection.")
        return

    st.subheader("2. Results")
    annotated, detections = run_detection(model, image, conf)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original", width="stretch")
    with col2:
        st.image(annotated, caption="Detected", width="stretch")

    counts = Counter(d["class"] for d in detections)
    paired_classes = {name for pair in pairs for name in pair}
    standalone_classes = [n for n in class_names if n in counts and n not in paired_classes]

    render_status_banner(pairs, counts)

    metric_items = list(pairs) + [(name, None) for name in standalone_classes]
    if metric_items:
        cols = st.columns(len(metric_items))
        for col, (pos, neg) in zip(cols, metric_items):
            if neg is None:
                col.metric(pos, counts[pos])
            else:
                seen = counts[pos] + counts[neg]
                compliance = (counts[pos] / seen * 100) if seen else None
                col.metric(f"{pos} compliance", f"{compliance:.0f}%" if compliance is not None else "—", f"{counts[pos]} ok / {counts[neg]} missing")

    st.subheader("3. Detections")
    if detections:
        st.dataframe(pd.DataFrame(detections), width="stretch", hide_index=True)
    else:
        st.info("No detections above the confidence threshold. Try lowering it in the sidebar.")


if __name__ == "__main__":
    main()
