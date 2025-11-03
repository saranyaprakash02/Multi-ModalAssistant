# 🧠 Multi-Modal Assistant (Image + Text)

## 📘 Project Overview
The **Multi-Modal Assistant** is an AI application that allows users to upload an image and ask questions about it.  
It combines **computer vision** (YOLOv8) with **language understanding** (LLaMA 3 via Ollama), enabling the system to detect objects in images and generate text-based answers locally — without using any external APIs.

---

## ⚙️ Requirements

### 🧩 Software & Libraries
| Component | Purpose | Installation |
|------------|----------|--------------|
| Python 3.10+ | Programming Language | [Python.org](https://www.python.org/) |
| Streamlit | Frontend Web Framework | `pip install streamlit` |
| Pillow (PIL) | Image Processing | `pip install pillow` |
| Ultralytics (YOLOv8) | Object Detection | `pip install ultralytics` |
| Ollama | Local LLM Engine | [Install Ollama](https://ollama.ai/download) |
| re | Regex Cleaning (Built-in) | Built-in |

### 🖥️ Hardware
- Minimum 8 GB RAM (Recommended 16 GB+ for LLaMA 3)
- CPU or GPU supported by Ollama
- Disk space: ~10 GB (for YOLO & LLaMA models)

---

## 🧭 Workflow

### Step 1 — Image Upload
User uploads an image file (`.jpg`, `.jpeg`, or `.png`) through the Streamlit interface.

### Step 2 — Object Detection
YOLOv8 model analyzes the image and identifies objects (e.g., “car”, “tree”, “planet”).  
The detected object labels are extracted and passed to the language model.

### Step 3 — User Query
User enters a question about the image (e.g., “What color is the planet in this image?”).

### Step 4 — Reasoning
Ollama (running locally) takes both the detected objects and the user’s question as context, and generates a **concise, factual answer** using the **LLaMA 3** model.

### Step 5 — Output Display
The app streams and displays the answer dynamically within the Streamlit UI.

---

## 🧩 Solution Architecture

```
        ┌─────────────┐
        │  Streamlit  │   ← User uploads image & types question
        └──────┬──────┘
               │
               ▼
        ┌─────────────┐
        │    YOLOv8   │   ← Detects objects inside image
        └──────┬──────┘
               │ (Detected labels)
               ▼
        ┌─────────────┐
        │   LLaMA 3   │   ← Local reasoning & answering
        │ (via Ollama)│
        └──────┬──────┘
               │ (Answer)
               ▼
        ┌─────────────┐
        │  Streamlit  │   ← Displays response
        └─────────────┘
```

---

## 🧰 Setup Instructions

### 1️⃣ Install Dependencies
```bash
pip install streamlit pillow ultralytics ollama
```

### 2️⃣ Run Ollama
```bash
ollama run llama3
```

### 3️⃣ Launch Streamlit App
```bash
streamlit run multi_modal_app.py
```

---

## ⚠️ Issues Faced & Rectifications

| Issue | Cause | Solution |
|--------|--------|-----------|
| `ModuleNotFoundError: No module named 'ultralytics'` | YOLO library missing | Installed using `pip install ultralytics` |
| `Ollama returned an error: illegal base64 data` | Direct image encoding error | Replaced with YOLO-based detection text for LLM input |
| App stuck on “Processing...” | No LLM response streaming | Added safe streaming with `ollama.chat(stream=True)` |
| `use_column_width` warning | Deprecated parameter in Streamlit | Updated to `use_container_width=True` |
| Delay on first run | YOLO weights download | Cached YOLO model using `@st.cache_resource` |

---

## 🧠 Concepts Involved

| Concept | Description |
|----------|-------------|
| **Multi-Modal AI** | Combining multiple data types (text + image) for contextual understanding |
| **YOLOv8** | Real-time object detection model used for identifying objects in images |
| **LLaMA 3** | Large Language Model used for generating human-like responses |
| **Ollama** | Local LLM runtime engine to run open-source models like LLaMA |
| **Streamlit** | Lightweight UI framework for building AI dashboards quickly |

---

## 🏁 Outcome
This project demonstrates how **local AI models** can be combined for **multi-modal reasoning**, performing both **visual detection** and **text-based inference** offline — ensuring privacy, efficiency, and full control.

