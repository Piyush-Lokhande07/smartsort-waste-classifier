import io
import html
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="SmartSort — Waste Classifier",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BIN_GUIDE = {
    "cardboard": ("Dry Recyclable (Blue Bin)", "Flatten boxes and keep dry before recycling."),
    "glass": ("Glass Recycling Stream", "Empty and rinse bottles or jars; remove metal caps."),
    "metal": ("Metal Recycling Stream", "Rinse food or drink cans before placing in the bin."),
    "paper": ("Dry Recyclable (Blue Bin)", "Keep clean and dry; soiled paper goes to general waste."),
    "plastic": ("Plastic Recycling Stream", "Empty and rinse containers; check local resin codes."),
    "trash": ("General Waste (Black Bin)", "Non-recyclable or contaminated mixed waste."),
}


def render_html(raw: str) -> None:
    cleaned = "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_styles() -> None:
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #0F172A;
        }
        [data-testid="stAppViewContainer"] { background-color: #F8FAFC; }
        header[data-testid="stHeader"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stToolbarActions"],
        [data-testid="stAppDeployButton"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stMainMenu"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }

        .block-container {
            max-width: 1040px;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
        }

        .stButton > button, .stDownloadButton > button {
            border-radius: 9px !important;
            font-weight: 500 !important;
            font-size: 0.875rem !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.15s ease !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #059669 !important;
            border: 1px solid #059669 !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #047857 !important;
            border-color: #047857 !important;
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            color: #0F172A !important;
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
            background-color: #F1F5F9 !important;
            border-color: #CBD5E1 !important;
        }

        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            border: 1.5px dashed #CBD5E1 !important;
            border-radius: 12px !important;
            padding: 1.4rem 1rem !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #059669 !important;
            background-color: #F0FDF9 !important;
        }

        .ss-divider { height: 1px; background: #E2E8F0; margin: 0.9rem 0 1.8rem 0; }
        .ss-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.4rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .ss-tag {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            color: #065F46;
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 0.9rem;
        }
        .ss-pill {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 500;
            color: #334155;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            padding: 4px 11px;
            border-radius: 999px;
            margin: 0 6px 6px 0;
        }
        .ss-kv {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 1rem;
            padding: 0.65rem 0;
            border-bottom: 1px solid #F1F5F9;
            font-size: 0.86rem;
        }
        .ss-kv:last-child { border-bottom: none; padding-bottom: 0; }
        .ss-kv-k {
            color: #64748B;
            flex-shrink: 0;
        }
        .ss-kv-v {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            font-weight: 500;
            color: #0F172A;
            text-align: right;
        }

        .ss-prob-row { margin-bottom: 0.72rem; }
        .ss-prob-row:last-child { margin-bottom: 0; }
        .ss-prob-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.84rem;
            margin-bottom: 0.28rem;
        }
        .ss-prob-track {
            width: 100%;
            height: 7px;
            background: #F1F5F9;
            border-radius: 999px;
            overflow: hidden;
        }
        .ss-prob-top { height: 100%; background: #059669; border-radius: 999px; }
        .ss-prob-rest { height: 100%; background: #94A3B8; border-radius: 999px; }

        .ss-empty {
            background: #FFFFFF;
            border: 1.5px dashed #CBD5E1;
            border-radius: 14px;
            padding: 3rem 1.5rem;
            text-align: center;
            color: #64748B;
            font-size: 0.88rem;
            line-height: 1.55;
        }
        </style>
        """
    )


@st.cache_resource(show_spinner="Loading ONNX model...")
def load_model(
    model_path: str = "waste_classifier.onnx",
    labels_path: str = "class_names.json",
):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model file: {model_path}")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Missing labels file: {labels_path}")

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    with open(labels_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    specs = {
        "input_name": session.get_inputs()[0].name,
        "input_shape": str(session.get_inputs()[0].shape),
        "size_mb": os.path.getsize(model_path) / (1024 * 1024),
    }
    return session, classes, specs


def predict(
    image: Image.Image,
    session: ort.InferenceSession,
    classes: List[str],
    input_name: str,
) -> Dict[str, float]:
    img = image.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.transpose((arr - mean) / std, (2, 0, 1))[None, ...]

    logits = session.run(None, {input_name: inp})[0][0]
    exp = np.exp(logits - np.max(logits))
    probs = exp / np.sum(exp)
    return {classes[i]: float(probs[i]) for i in range(len(classes))}


def set_page(name: str) -> None:
    st.session_state["page"] = name


def render_header(specs: dict) -> str:
    if "page" not in st.session_state:
        st.session_state["page"] = "Overview"

    active = st.session_state["page"]
    col_brand, col_nav = st.columns([1.8, 1.0], vertical_alignment="center")

    with col_brand:
        render_html(
            f"""
            <div style="display:flex;align-items:center;gap:10px;">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                    <rect x="2" y="2" width="20" height="20" rx="6" fill="#ECFDF5" stroke="#059669" stroke-width="1.6"/>
                    <path d="M8.5 14.5L12 8.5L15.5 14.5H8.5Z" stroke="#059669" stroke-width="1.6" stroke-linejoin="round"/>
                </svg>
                <span style="font-size:1.05rem;font-weight:700;letter-spacing:-0.02em;">SmartSort</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#065F46;
                             background:#ECFDF5;border:1px solid #A7F3D0;padding:2px 8px;border-radius:999px;">
                    {specs['size_mb']:.1f} MB ONNX
                </span>
            </div>
            """
        )

    with col_nav:
        b1, b2 = st.columns(2, gap="small")
        with b1:
            st.button(
                "Overview",
                type="primary" if active == "Overview" else "secondary",
                use_container_width=True,
                on_click=set_page,
                args=("Overview",),
            )
        with b2:
            st.button(
                "Classify",
                type="primary" if active == "Classify" else "secondary",
                use_container_width=True,
                on_click=set_page,
                args=("Classify",),
            )

    render_html('<div class="ss-divider"></div>')
    return st.session_state["page"]


def render_overview(classes: List[str], specs: dict) -> None:
    left, right = st.columns([1.25, 1.0], gap="large", vertical_alignment="center")

    with left:
        pills = "".join(f'<span class="ss-pill">{html.escape(c.capitalize())}</span>' for c in classes)
        render_html(
            f"""
            <div class="ss-tag">Automated Waste Classification</div>
            <h1 style="font-size:clamp(1.8rem,3vw,2.4rem);font-weight:700;line-height:1.15;
                       letter-spacing:-0.03em;margin:0 0 0.85rem 0;">
                SmartSort AI
            </h1>
            <p style="font-size:0.98rem;line-height:1.65;color:#475569;margin:0 0 1.25rem 0;">
                An image classification model trained with transfer learning on 8,811 combined waste images
                to sort photos across {len(classes)} material categories and return structured predictions
                with disposal guidance.
            </p>
            <div style="margin-bottom:1.4rem;">{pills}</div>
            """
        )
        c_btn, _ = st.columns([1.0, 1.1])
        with c_btn:
            st.button(
                "Upload & Classify Image",
                type="primary",
                use_container_width=True,
                on_click=set_page,
                args=("Classify",),
            )

    with right:
        render_html(
            f"""
            <div class="ss-card">
                <div style="font-size:0.92rem;font-weight:600;margin-bottom:0.75rem;">
                    Model Specifications
                </div>
                <div class="ss-kv"><span class="ss-kv-k">Architecture</span><span class="ss-kv-v">EfficientNet-B2 (Transfer Learning)</span></div>
                <div class="ss-kv"><span class="ss-kv-k">Dataset</span><span class="ss-kv-v">TrashNet + Kaggle (8,811 images)</span></div>
                <div class="ss-kv"><span class="ss-kv-k">Runtime Format</span><span class="ss-kv-v">ONNX Runtime (CPU)</span></div>
                <div class="ss-kv"><span class="ss-kv-k">Model Size</span><span class="ss-kv-v">{specs['size_mb']:.2f} MB</span></div>
                <div class="ss-kv"><span class="ss-kv-k">Input Tensor</span><span class="ss-kv-v">{html.escape(specs['input_shape'])}</span></div>
                <div class="ss-kv"><span class="ss-kv-k">Preprocessing</span><span class="ss-kv-v">224x224 RGB · ImageNet Norm</span></div>
            </div>
            """
        )


def render_classifier(session: ort.InferenceSession, classes: List[str], specs: dict) -> None:
    col_in, col_out = st.columns([1.0, 1.1], gap="large")

    image_obj = None
    filename = ""

    with col_in:
        uploaded = st.file_uploader(
            "Upload a waste image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Upload a clear photo of a single waste item.",
        )
        if uploaded is not None:
            try:
                image_obj = Image.open(io.BytesIO(uploaded.getvalue()))
                filename = uploaded.name
                st.image(image_obj, use_container_width=True)
                st.caption(f"{filename} ({image_obj.size[0]} x {image_obj.size[1]} px)")
            except Exception:
                st.error("Could not read this image file. Please try another JPG or PNG.")
                image_obj = None

    with col_out:
        if image_obj is None:
            render_html(
                """
                <div class="ss-empty">
                    <div style="font-weight:600;color:#0F172A;font-size:0.95rem;margin-bottom:0.35rem;">
                        Waiting for an image
                    </div>
                    Upload a photo on the left to classify it across all 6 waste categories
                    and download the JSON output.
                </div>
                """
            )
            return

        with st.spinner("Classifying..."):
            scores = predict(image_obj, session, classes, specs["input_name"])

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_label, top_conf = ranked[0]
        bin_name, tip = BIN_GUIDE.get(top_label.lower(), ("General Check", "Verify local sorting guidelines."))

        # Primary prediction card
        render_html(
            f"""
            <div class="ss-card" style="margin-bottom:1rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
                    <span style="font-size:0.74rem;font-weight:600;color:#065F46;background:#ECFDF5;
                                 border:1px solid #A7F3D0;padding:3px 9px;border-radius:999px;">
                        {html.escape(bin_name)}
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace;font-size:0.95rem;font-weight:700;color:#059669;">
                        {top_conf:.1%}
                    </span>
                </div>
                <div style="font-size:0.78rem;color:#64748B;">Predicted Class</div>
                <div style="font-size:1.65rem;font-weight:700;letter-spacing:-0.025em;margin:0.1rem 0 0.5rem 0;">
                    {html.escape(top_label.capitalize())}
                </div>
                <div style="font-size:0.85rem;color:#475569;line-height:1.5;">
                    {html.escape(tip)}
                </div>
            </div>
            """
        )

        # 6-class probability breakdown
        bars = []
        for idx, (cls_name, prob) in enumerate(ranked):
            fill_cls = "ss-prob-top" if idx == 0 else "ss-prob-rest"
            width_pct = min(max(prob * 100.0, 0.8 if prob > 0 else 0.0), 100.0)
            bars.append(
                f"""
                <div class="ss-prob-row">
                    <div class="ss-prob-head">
                        <span style="font-weight:500;">{html.escape(cls_name.capitalize())}</span>
                        <span style="font-family:'JetBrains Mono',monospace;color:#475569;font-size:0.8rem;">{prob:.1%}</span>
                    </div>
                    <div class="ss-prob-track">
                        <div class="{fill_cls}" style="width:{width_pct:.1f}%;"></div>
                    </div>
                </div>
                """
            )

        render_html(
            f"""
            <div class="ss-card" style="margin-bottom:0.9rem;">
                <div style="font-size:0.88rem;font-weight:600;margin-bottom:0.85rem;">
                    All Class Probabilities
                </div>
                {''.join(bars)}
            </div>
            """
        )

        export_data = json.dumps(
            {
                "filename": filename,
                "predicted_class": top_label,
                "confidence": round(top_conf, 4),
                "recommended_bin": bin_name,
                "probabilities": {k: round(v, 4) for k, v in ranked},
            },
            indent=2,
        )
        st.download_button(
            "Download Prediction JSON",
            data=export_data,
            file_name=f"{Path(filename).stem}_prediction.json",
            mime="application/json",
            use_container_width=True,
        )


def main() -> None:
    inject_styles()
    try:
        session, classes, specs = load_model()
    except Exception as exc:
        st.error(f"Could not start SmartSort: {exc}")
        st.stop()

    page = render_header(specs)
    if page == "Overview":
        render_overview(classes, specs)
    else:
        render_classifier(session, classes, specs)


if __name__ == "__main__":
    main()
