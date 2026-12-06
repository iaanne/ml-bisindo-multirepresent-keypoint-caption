"""Phase 1 — Dashboard Streamlit lokal untuk BISINDO.

Jalankan:  streamlit run deployment/app_lokal.py
Mode: Raw Frame / Keypoint / Fusion (terbaik + terbaik).
"""
import hashlib
import html
import json

import cv2
import numpy as np
import streamlit as st
from streamlit.components.v1 import html as comp_html

from config import BUNDLE, CLASSES, IDX_TO_LABEL, META, PREPROC
from inference import Debouncer, available_models, predict, topk
from preprocess_runtime import FLIP_WEBCAM, FrameBuffer, HandExtractor

DEMO_LABELS = ["halo", "terimakasih", "tolong", "maaf", "A"]

st.set_page_config(page_title="BISINDO — Deploy Lokal", layout="wide")
st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --paper: #f4efe5;
        --sheet: #fbf8f1;
        --plate: #0f0d0b;
        --ink: #191512;
        --ink-soft: #5e5548;
        --rule: #d9d0bf;
        --rule-strong: #b9ad99;
        --marigold: #b86e00;
        --oxide: #c8402a;
    }
    .stApp, [data-testid="stHeader"] {
        background: var(--paper);
        color: var(--ink);
    }
    [data-testid="stHeader"] { border-bottom: 1px solid var(--rule); }
    .block-container {
        max-width: 1440px;
        padding: 2rem clamp(1rem, 3vw, 2.5rem) 3rem;
    }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }
    h1, h2, h3 {
        font-family: Georgia, "Times New Roman", serif;
        font-weight: 500;
        letter-spacing: -0.025em;
    }
    h1 { font-size: clamp(2rem, 4vw, 3rem); margin: 0.1rem 0 0.2rem; }
    h2 { font-size: 1.65rem; }
    .masthead {
        display: flex;
        justify-content: space-between;
        align-items: end;
        gap: 1.5rem;
        padding: 0 0 1.25rem;
        border-bottom: 1px solid var(--rule-strong);
        margin-bottom: 1.4rem;
    }
    .wordmark {
        color: var(--ink);
        font: 500 1.15rem Georgia, "Times New Roman", serif;
        white-space: nowrap;
    }
    .wordmark span { color: var(--marigold); }
    .eyebrow, .section-label {
        color: var(--ink-soft);
        font-size: 0.72rem;
        font-weight: 650;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .masthead p { margin: 0; color: var(--ink-soft); }
    [data-testid="stRadio"] label, [data-testid="stMultiSelect"] label,
    [data-testid="stToggle"] label, [data-testid="stCameraInput"] label {
        color: var(--ink-soft);
        font-size: 0.82rem;
    }
    [data-baseweb="select"] > div, [data-testid="stMultiSelect"] [role="combobox"] {
        border-color: var(--rule-strong);
        border-radius: 2px;
        background: var(--sheet);
    }
    [data-testid="stRadio"] [role="radiogroup"] { gap: 0.35rem 1rem; }
    [data-testid="stButton"] button {
        min-height: 2.6rem;
        border: 1px solid var(--ink);
        border-radius: 2px;
        background: var(--ink);
        color: var(--sheet);
        font-weight: 600;
        transition: background 150ms ease, border-color 150ms ease;
    }
    [data-testid="stButton"] button:hover {
        border-color: var(--marigold);
        background: var(--marigold);
        color: white;
    }
    [data-testid="stButton"] button:focus-visible,
    [data-baseweb="select"]:focus-within,
    [data-testid="stRadio"] input:focus-visible {
        outline: 2px solid var(--marigold);
        outline-offset: 2px;
    }
    [data-testid="stCameraInput"] {
        padding: 1rem;
        border: 1px solid var(--rule-strong);
        background: var(--plate);
        color: var(--sheet);
    }
    [data-testid="stCameraInput"] p,
    [data-testid="stCameraInput"] label { color: var(--sheet); }
    [data-testid="stCameraInput"] button {
        border-radius: 2px;
    }
    [data-testid="stProgress"] > div > div > div {
        background: var(--marigold);
    }
    [data-testid="stMetric"] {
        padding: 0.8rem 0;
        border-top: 1px solid var(--rule);
        border-bottom: 1px solid var(--rule);
    }
    [data-testid="stMetricValue"] {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 2.8rem;
        line-height: 1.15;
    }
    [data-testid="stExpander"] {
        border: 0;
        border-top: 1px solid var(--rule);
        border-radius: 0;
    }
    hr { border-color: var(--rule); }
    .buffer-ticks { display: flex; gap: 4px; margin: 0.65rem 0 0.25rem; }
    .buffer-ticks span { height: 5px; flex: 1; background: var(--rule); }
    .buffer-ticks span.filled { background: var(--marigold); }
    .buffer-caption { color: var(--ink-soft); font-size: 0.78rem; }
    .prediction-word {
        min-height: 1.1em;
        color: var(--ink);
        font: 500 clamp(3rem, 7vw, 5.5rem)/1.05 Georgia, "Times New Roman", serif;
        letter-spacing: -0.04em;
        overflow-wrap: anywhere;
    }
    .prediction-empty {
        padding: 1.3rem 0;
        color: var(--ink-soft);
        font: italic 1.3rem Georgia, "Times New Roman", serif;
    }
    .caption-box {
        min-height: 2.6rem;
        padding: 0.7rem 0.9rem;
        background: #f7f3ea;
        border: 1px solid var(--rule);
        color: var(--ink);
        font: 500 1.15rem/1.45 Georgia, "Times New Roman", serif;
        overflow-wrap: anywhere;
    }
    @media (max-width: 700px) {
        .block-container { padding-top: 1rem; }
        .masthead { align-items: start; flex-direction: column; gap: 0.7rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { scroll-behavior: auto !important; transition-duration: 0.01ms !important; }
    }
    </style>
    <div class="masthead">
      <div>
        <div class="wordmark">BISINDO<span>.</span></div>
        <div class="eyebrow">Pengenalan isyarat · deployment lokal</div>
      </div>
      <div>
        <h1>Ruang Isyarat</h1>
        <p>Ambil beberapa frame hingga buffer cukup, lalu jalankan prediksi.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle_has_models = bool(
    META and BUNDLE.exists() and any(BUNDLE.glob("model_*.pth"))
)
if not bundle_has_models:
    st.info("Bobot model belum tersedia. Mode Demo bisa dipakai sekarang; prediksi sungguhan perlu deploy_bundle.")

if "buffer" not in st.session_state:
    st.session_state.buffer = FrameBuffer()
if "debouncer" not in st.session_state:
    st.session_state.debouncer = Debouncer(window=3)
if "last_hash" not in st.session_state:
    st.session_state.last_hash = None
if "demo_prediction" not in st.session_state:
    st.session_state.demo_prediction = None
if "caption_words" not in st.session_state:
    st.session_state.caption_words = []
if "last_stable" not in st.session_state:
    st.session_state.last_stable = None

default_app_mode = "Prediksi model" if bundle_has_models else "Demo"
app_mode = st.radio(
    "Mode aplikasi",
    ["Demo", "Prediksi model"],
    horizontal=True,
    index=["Demo", "Prediksi model"].index(default_app_mode),
    help="Demo hanya menampilkan contoh UI; Prediksi model memakai kamera, MediaPipe, dan bobot terlatih.",
)

st.divider()
left, right = st.columns([1.35, 1], gap="large")

if app_mode == "Demo":
    with left:
        st.markdown('<div class="section-label">Pelat kamera · mode demo</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="min-height:320px;display:grid;place-items:center;'
            'padding:2rem;background:#0f0d0b;color:#fbf8f1;text-align:center">'
            '<div><div style="font:italic 1.5rem Georgia,serif">Pratinjau demo</div>'
            '<div style="margin-top:.7rem;color:#c9c0b3;font-size:.85rem">'
            'Kamera dan model tidak dijalankan dalam mode ini.</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="buffer-ticks" aria-hidden="true">'
            + "".join("<span></span>" for _ in range(int(PREPROC.get("max_frames", 16))))
            + '</div><div class="buffer-caption">MODE DEMO · buffer kamera tidak digunakan</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="section-label">Simulasikan hasil</div>', unsafe_allow_html=True)
        demo_label = st.selectbox("Contoh isyarat", DEMO_LABELS)
        st.caption("Label dan probabilitas contoh di bawah ini disimulasikan, bukan hasil prediksi model.")
        if st.button("Tampilkan simulasi", type="primary"):
            st.session_state.demo_prediction = demo_label
        demo_prediction = st.session_state.demo_prediction
        if demo_prediction:
            st.markdown(
                f'<div class="prediction-word">{html.escape(demo_prediction)}</div>',
                unsafe_allow_html=True,
            )
            st.progress(0.86, text="Confidence simulasi 86,0%")
            st.markdown('<div class="section-label">Pembacaan lain · simulasi</div>', unsafe_allow_html=True)
            alternatives = [label for label in DEMO_LABELS if label != demo_prediction][:2]
            st.table({
                "Label contoh": alternatives,
                "Probabilitas simulasi": ["9,0%", "5,0%"],
            })
        else:
            st.markdown(
                '<div class="prediction-empty">Contoh prediksi</div>'
                '<p class="buffer-caption">Pilih isyarat, lalu tampilkan simulasi.</p>',
                unsafe_allow_html=True,
            )
else:
    avail = available_models()
    if not bundle_has_models:
        st.warning("Mode prediksi belum siap: deploy_bundle dan bobot model belum tersedia. Pilih mode Demo untuk melihat antarmuka.")
    else:
        try:
            if "extractor" not in st.session_state:
                st.session_state.extractor = HandExtractor()
        except (ImportError, AttributeError) as exc:
            st.error(
                "MediaPipe yang terpasang tidak menyediakan API `solutions` yang dibutuhkan. "
                "Pasang versi proyek dengan `python -m pip install mediapipe==0.10.9`, "
                "lalu jalankan ulang Streamlit."
            )
            st.caption(f"Detail teknis: {exc}")
        else:
            st.markdown('<div class="section-label">Pilih mode dan model</div>', unsafe_allow_html=True)
            control_mode, control_models = st.columns([1, 1.5])
            with control_mode:
                mode_label = st.radio(
                    "Mode prediksi",
                    ["Raw Frame", "Keypoint", "Fusion (terbaik + terbaik)"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="prediction_mode",
                )
            mode = {"Raw Frame": "frame", "Keypoint": "keypoint", "Fusion (terbaik + terbaik)": "fusion"}[mode_label]
            if mode == "frame":
                choices = avail["frame"] or ["3DCNN", "CNN_BiLSTM", "VideoSwin"]
                default = [META.get("best_frame_model", choices[0])] if META.get("best_frame_model") in choices else [choices[0]]
            elif mode == "keypoint":
                choices = avail["keypoint"] or ["BiLSTM_CTC", "STARK", "SLGTformer"]
                default = [META.get("best_kp_model", choices[0])] if META.get("best_kp_model") in choices else [choices[0]]
            else:
                choices = (avail["frame"] or ["3DCNN"]) + (avail["keypoint"] or ["STARK"])
                best_f = META.get("best_frame_model")
                best_k = META.get("best_kp_model")
                default = [m for m in [best_f, best_k] if m in choices] or choices[:2]
            with control_models:
                selected = st.multiselect("Model yang dipakai", choices, default=default)

            with st.expander("Pengaturan sesi"):
                settings_left, settings_right = st.columns(2)
                with settings_left:
                    tts = st.toggle("Text-to-Speech (id-ID)", value=False)
                with settings_right:
                    flip_ui = st.toggle("Feed kamera sudah mirror", value=FLIP_WEBCAM)

            frame_names = [m for m in selected if m in avail["frame"]]
            kp_names = [m for m in selected if m in avail["keypoint"]]
            with left:
                st.markdown('<div class="section-label">Pelat kamera</div>', unsafe_allow_html=True)
                cam = st.camera_input("Ambil frame (klik berulang, tiap klik = 1 frame baru)")
                if cam is not None:
                    digest = hashlib.md5(cam.getvalue()).hexdigest()
                    if digest != st.session_state.last_hash:
                        frame = cv2.imdecode(np.frombuffer(cam.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                        pose, box, nh = st.session_state.extractor.process(frame)
                        st.session_state.buffer.append(frame, pose, box, flip=flip_ui)
                        st.session_state.last_hash = digest
                        st.rerun()
                    preview = cv2.flip(cv2.imdecode(np.frombuffer(cam.getvalue(), np.uint8), cv2.IMREAD_COLOR), 1)
                    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), use_container_width=True,
                             caption="Preview (di-mirror agar seperti cermin)")
                buffered = len(st.session_state.buffer.items)
                max_frames = int(PREPROC.get("max_frames", 16))
                filled = min(buffered, max_frames)
                ticks = "".join(
                    '<span class="filled"></span>' if i < filled else "<span></span>"
                    for i in range(max_frames)
                )
                st.markdown(
                    f'<div class="buffer-ticks" aria-hidden="true">{ticks}</div>'
                    f'<div class="buffer-caption">BUFFER&nbsp; {buffered}/{max_frames} frame'
                    f' · {"siap diprediksi" if st.session_state.buffer.ready() else "menunggu frame"}</div>',
                    unsafe_allow_html=True,
                )

            with right:
                st.markdown('<div class="section-label">Isyarat</div>', unsafe_allow_html=True)
                if st.button("Prediksi", type="primary", disabled=not (selected and st.session_state.buffer.ready())):
                    buf = st.session_state.buffer
                    ft = buf.frames_tensor() if mode in ("frame", "fusion") else None
                    kt = buf.keypoint_tensor() if mode in ("keypoint", "fusion") else None
                    with st.spinner("Inferensi..."):
                        probs, by_type = predict(mode, frame_names, kp_names, ft, kt)
                    label = IDX_TO_LABEL.get(int(probs.argmax()), "?")
                    stable = st.session_state.debouncer.update(label)
                    if stable:
                        if stable != st.session_state.last_stable:
                            st.session_state.caption_words.append(stable)
                            st.session_state.last_stable = stable
                    else:
                        st.session_state.last_stable = None
                    prediction = html.escape(stable or label)
                    st.markdown(f'<div class="prediction-word">{prediction}</div>', unsafe_allow_html=True)
                    st.caption("Stabil setelah prediksi sama 3 kali berturut-turut.")
                    conf = float(probs.max())
                    st.progress(conf, text="Confidence %.1f%%" % (conf * 100))
                    st.markdown('<div class="section-label">Pembacaan lain</div>', unsafe_allow_html=True)
                    st.table({"Label": [l for l, _ in topk(probs, 3)],
                              "Probabilitas": ["%.1f%%" % (p * 100) for _, p in topk(probs, 3)]})
                    if mode == "fusion":
                        st.caption("Frame vs Keypoint (sebelum fusion):")
                        for k, v in by_type.items():
                            st.write("  %s → %s (%.1f%%)" % (k, IDX_TO_LABEL.get(int(v.argmax()), "?"), v.max() * 100))
                    if stable and tts:
                        text = json.dumps(stable)
                        comp_html(
                            "<script>const u=new SpeechSynthesisUtterance(%s);"
                            "u.lang='id-ID';u.rate=0.9;speechSynthesis.cancel();"
                            "speechSynthesis.speak(u);</script>" % text,
                            height=0,
                        )
                else:
                    st.markdown(
                        '<div class="prediction-empty">Belum ada prediksi</div>'
                        '<p class="buffer-caption">Isi buffer kamera, lalu pilih <b>Prediksi</b>.</p>',
                        unsafe_allow_html=True,
                    )

                caption_text = " ".join(st.session_state.caption_words)
                st.markdown('<div class="section-label">Caption</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="caption-box">%s</div>'
                    % (html.escape(caption_text) if caption_text else "&hellip;"),
                    unsafe_allow_html=True,
                )
                cap_col1, cap_col2 = st.columns(2)
                if cap_col1.button("Hapus caption", disabled=not caption_text):
                    st.session_state.caption_words = []
                    st.session_state.last_stable = None
                    st.rerun()
                if cap_col2.button("Bacakan caption", disabled=not caption_text):
                    text = json.dumps(caption_text)
                    comp_html(
                        "<script>const u=new SpeechSynthesisUtterance(%s);"
                        "u.lang='id-ID';u.rate=0.9;speechSynthesis.cancel();"
                        "speechSynthesis.speak(u);</script>" % text,
                        height=0,
                    )

                if st.button("Reset buffer"):
                    st.session_state.buffer.reset()
                    st.session_state.debouncer.reset()
                    st.session_state.last_hash = None
                    st.rerun()

st.divider()
st.subheader("Konfigurasi yang dipakai")
st.json({
    "classes": len(CLASSES),
    "max_frames": PREPROC.get("max_frames", 16),
    "img_size": PREPROC.get("img_size", 224),
    "hand_dim": PREPROC.get("hand_dim", 126),
    "hand_crop": PREPROC.get("hand_crop", {}).get("enabled", True),
    "flip_webcam": FLIP_WEBCAM,
    "best_frame": META.get("best_frame_model"),
    "best_keypoint": META.get("best_kp_model"),
})
