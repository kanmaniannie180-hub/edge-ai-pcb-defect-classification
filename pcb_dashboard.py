"""
PCB VisionGuard - Streamlit dashboard.

Upload a PCB image -> ONNX model predicts the defect class -> the app decides
"auto" (confident) or "review" (a person checks it) -> every inspection is logged.

Run:  streamlit run pcb_dashboard.py
"""

import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from onnx_predictor import CLASSES, MODEL_PATH, OnnxPredictor, decide

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "history" / "inspections.db"
MODEL_NAME = "EfficientNet-B0 (ONNX, trained on 505 trainval images)"
DEFAULT_THRESHOLD = 0.80  # placeholder until calibrated for this model (see README)

st.set_page_config(page_title="PCB VisionGuard", layout="wide")


# ---------- history database ----------
def get_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT, filename TEXT, predicted TEXT, confidence REAL,
            decision TEXT, threshold REAL, review_label TEXT, reviewed_at TEXT,
            model TEXT, latency_ms REAL
        )""")
    con.commit()
    return con


def save_inspection(con, filename, result, decision, threshold):
    cur = con.execute(
        """INSERT INTO inspections (time, filename, predicted, confidence, decision, threshold,
           review_label, reviewed_at, model, latency_ms)
           VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)""",
        (datetime.now().isoformat(timespec="seconds"), filename, result["label"],
         result["confidence"], decision, threshold, MODEL_NAME, result["latency_ms"]),
    )
    con.commit()
    return cur.lastrowid


def save_review(con, row_id, label):
    con.execute("UPDATE inspections SET review_label=?, reviewed_at=? WHERE id=?",
                (label, datetime.now().isoformat(timespec="seconds"), row_id))
    con.commit()


@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    return OnnxPredictor()


# ---------- layout ----------
st.title("PCB VisionGuard")
st.caption("Defect classification for PCB images, with a human-review step for uncertain cases.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Auto-accept confidence threshold", 0.50, 0.99, DEFAULT_THRESHOLD, 0.01,
                          help="Predictions below this go to a person for review.")
    st.caption("The default 0.80 is a placeholder. It has not been calibrated for this model yet.")
    st.divider()
    st.caption(f"Model: {MODEL_NAME}")
    st.caption("Grouped 5-fold CV accuracy: 75.1% (EfficientNet-B0, benchmark recipe). "
               "The 127-image holdout was not used for any decision.")

try:
    predictor = load_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

con = get_db()

uploaded = st.file_uploader("Upload a PCB image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded is not None:
    data = uploaded.getvalue()
    try:
        result = predictor.predict(data)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    decision = decide(result["confidence"], threshold)

    # Save each distinct upload once per threshold, even if Streamlit reruns the page.
    key = hashlib.sha1(data + str(threshold).encode()).hexdigest()
    if st.session_state.get("last_key") != key:
        st.session_state["last_key"] = key
        st.session_state["last_row"] = save_inspection(con, uploaded.name, result, decision, threshold)
    row_id = st.session_state["last_row"]

    left, right = st.columns([1, 1])
    with left:
        st.image(data, caption=uploaded.name, use_container_width=True)
    with right:
        st.metric("Predicted defect class", result["label"].replace("_", " "))
        st.metric("Confidence", f"{result['confidence']:.1%}")
        if decision == "auto":
            st.success("Decision: AUTO-ACCEPT (confidence above threshold)")
        else:
            st.warning("Decision: SEND TO REVIEW (confidence below threshold)")
        st.caption(f"Inference time on this PC (CPU): {result['latency_ms']} ms")

        st.markdown("**Top 3 classes**")
        st.dataframe(pd.DataFrame(result["top3"], columns=["class", "probability"]),
                     hide_index=True, use_container_width=True)

    if decision == "review":
        st.subheader("Review")
        choice = st.selectbox("Correct label", ["Keep predicted label"] + CLASSES, key="review_choice")
        if st.button("Save review"):
            label = result["label"] if choice == "Keep predicted label" else choice
            save_review(con, row_id, label)
            st.success(f"Saved review: {label}")

# ---------- history ----------
st.subheader("Inspection history")
hist = pd.read_sql_query(
    "SELECT id, time, filename, predicted, confidence, decision, review_label, reviewed_at, "
    "threshold, model, latency_ms FROM inspections ORDER BY id DESC", con)
if hist.empty:
    st.info("No inspections yet. Upload an image above.")
else:
    hist["confidence"] = hist["confidence"].round(3)
    st.dataframe(hist, hide_index=True, use_container_width=True)
    st.download_button("Download history (CSV)", hist.to_csv(index=False).encode("utf-8"),
                       file_name="inspections.csv", mime="text/csv")
