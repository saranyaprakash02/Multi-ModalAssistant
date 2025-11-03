import streamlit as st
from PIL import Image
import ollama
import re
import os
from ultralytics import YOLO

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="🧠 Offline Multi-Modal Assistant", layout="centered")

# ---------------- CUSTOM STYLES ----------------
st.markdown("""
<style>
    .reportview-container {
        background: #1e1e2f;
        color: white;
    }
    h1, h2, h3 {
        color: #00FFAA;
    }
    .stButton > button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .chat-box {
        background-color: #2b2b3d;
        color: white;
        padding: 1rem;
        border-radius: 12px;
        font-size: 1rem;
        line-height: 1.6;
        border-left: 4px solid #00FFAA;
        margin-top: 1rem;
    }
    .refresh-btn {
        display: flex;
        justify-content: center;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🧠 Offline Multi-Modal Assistant")
st.subheader("💡 Ask questions based on text and/or uploaded images using local LLaMA3 + YOLO")

# ---------------- YOLO MODEL ----------------
@st.cache_resource(show_spinner=False)
def load_yolo_model():
    local_weights = os.path.join("models", "yolov8n.pt")
    if os.path.exists(local_weights):
        return YOLO(local_weights)
    return YOLO("yolov8n.pt")

def detect_objects_yolo(pil_image, conf=0.35, max_labels=20):
    model = load_yolo_model()
    results = model.predict(pil_image, conf=conf, verbose=False)
    if not results or len(results) == 0:
        return []

    res = results[0]
    names = model.names
    if res.boxes is None or len(res.boxes) == 0:
        return []

    cls_indices = res.boxes.cls.tolist()
    from collections import Counter
    labels = [names[int(i)] for i in cls_indices]
    freq = Counter(labels)
    sorted_labels = [lab for lab, _ in freq.most_common(max_labels)]
    return sorted_labels

# ---------------- LLaMA STREAMING ----------------
def safe_stream_llama3(prompt: str):
    try:
        stream_iter = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": prompt}],
            stream=True
        )
        collected = ""
        for chunk in stream_iter:
            piece = ""

            if hasattr(chunk, "message") and getattr(chunk.message, "content", None):
                piece = chunk.message.content
            elif isinstance(chunk, dict):
                msg = chunk.get("message", {})
                if isinstance(msg, dict):
                    piece = msg.get("content", "") or ""
                else:
                    piece = chunk.get("content", "") or ""

            if not piece or not piece.strip():
                continue

            collected += piece
            yield collected

    except Exception as e:
        yield f"⚠️ LLaMA3 error: {e}"

# ---------------- FORM ----------------
with st.form("query_form"):
    uploaded_image = st.file_uploader("📷 Upload an image (optional)", type=["jpg", "jpeg", "png"])
    question = st.text_area("💬 Ask a question (about the image or general topic)")
    submitted = st.form_submit_button("🧠 Get Answer")

# ---------------- PROCESSING ----------------
if submitted and question.strip():
    # Case 1: If image is provided → detect + answer
    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="🖼️ Uploaded Image", use_container_width=True)

        with st.spinner("🔍 Detecting objects in the image..."):
            detected_objects = detect_objects_yolo(image, conf=0.35)
        detected_text = ", ".join(detected_objects) if detected_objects else "No recognizable objects detected."

        prompt = (
            "You are a concise and professional assistant. "
            "Answer strictly based on the detected objects and user's question. "
            f"Detected objects in the image: {detected_text}\n"
            f"User question: {question}\n\n"
            "Provide a clear, short, factual answer."
        )

    # Case 2: If NO image → answer purely text-based
    else:
        prompt = (
            "You are an intelligent assistant. "
            "Answer the following question clearly and concisely using your general knowledge:\n\n"
            f"User question: {question}\n\n"
            "Provide a helpful and factual answer."
        )

    answer_placeholder = st.empty()
    with st.spinner("🤖 Thinking..."):
        collected_text = ""
        for partial in safe_stream_llama3(prompt):
            clean = re.sub(r'\s+', ' ', partial).strip()
            collected_text = clean
            answer_placeholder.markdown(
                f"<div class='chat-box'>{clean}</div>",
                unsafe_allow_html=True
            )

    st.markdown("""
    <div class='refresh-btn'>
    <form action="" method="get">
    <button type="submit" class="stButton">🔄 Ask another question</button>
    </form>
    </div>
    """, unsafe_allow_html=True)
