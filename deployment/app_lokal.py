"""Phase 1 — Dashboard Streamlit lokal untuk BISINDO.

Jalankan:  streamlit run deployment/app_lokal.py
Mode: Raw Frame / Keypoint / Fusion (terbaik + terbaik).
"""
import hashlib
import json

import cv2
import numpy as np
import streamlit as st
from streamlit.components.v1 import html as comp_html

from config import BUNDLE, CLASSES, IDX_TO_LABEL, META, PREPROC
from inference import Debouncer, available_models, predict, topk
from preprocess_runtime import FLIP_WEBCAM, FrameBuffer, HandExtractor

st.set_page_config(page_title="BISINDO — Deploy Lokal", layout="wide")
st.title("BISINDO Recognition — Deploy Lokal")
st.caption("Pilih mode & model. Kamera depan: ambil beberapa frame sampai buffer terisi, lalu prediksi.")

if not META:
    st.warning("deploy_bundle belum ada. Unduh hasil Section 17 Kaggle ke folder deployment/deploy_bundle/.")

if "buffer" not in st.session_state:
    st.session_state.buffer = FrameBuffer()
if "debouncer" not in st.session_state:
    st.session_state.debouncer = Debouncer(window=3)
if "last_hash" not in st.session_state:
    st.session_state.last_hash = None
if "extractor" not in st.session_state:
    st.session_state.extractor = HandExtractor()

avail = available_models()
mode_label = st.radio(
    "Mode prediksi",
    ["Raw Frame", "Keypoint", "Fusion (terbaik + terbaik)"],
    horizontal=True,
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

selected = st.multiselect("Model yang dipakai", choices, default=default)
frame_names = [m for m in selected if m in avail["frame"]]
kp_names = [m for m in selected if m in avail["keypoint"]]
tts = st.toggle("Text-to-Speech (id-ID)", value=False)
flip_ui = st.toggle("Feed kamera sudah mirror", value=FLIP_WEBCAM)

left, right = st.columns([1, 1])
with left:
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
    st.write("Frame tersimpan: **%d**" % len(st.session_state.buffer.items))

with right:
    if st.button("Prediksi", type="primary", disabled=not (selected and st.session_state.buffer.ready())):
        buf = st.session_state.buffer
        ft = buf.frames_tensor() if mode in ("frame", "fusion") else None
        kt = buf.keypoint_tensor() if mode in ("keypoint", "fusion") else None
        with st.spinner("Inferensi..."):
            probs, by_type = predict(mode, frame_names, kp_names, ft, kt)
        label = IDX_TO_LABEL.get(int(probs.argmax()), "?")
        stable = st.session_state.debouncer.update(label)
        st.metric("Prediksi", stable or label,
                  help="Debounce 3 frame: keluar jika prediksi sama 3x berturut")
        conf = float(probs.max())
        st.progress(conf, text="Confidence %.1f%%" % (conf * 100))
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
