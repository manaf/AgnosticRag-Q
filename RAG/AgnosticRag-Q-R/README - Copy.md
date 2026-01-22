# AgnosticRag-Q

AgnosticRag-Q is a **provider-agnostic Retrieval-Augmented Generation (RAG) platform**
built around a **Core RAG API** and a **simple GUI for quick testing**.

The GUI **depends entirely on the Core RAG API** and contains no RAG logic itself.

---

## ✨ Key Highlights

- Core **RAG API** with clean, extensible architecture
- **Simple GUI for quick testing**, depends on the Core API
- Provider-agnostic design (LLMs, vector stores, data sources)
- Qdrant-based vector search
- Suitable for local development and production

---

## 🧠 Architecture Overview

```
Simple GUI (Quick Testing)
   ↓
Core RAG API (FastAPI)
   ↓
RAG Engine
   ├── LLM Providers
   ├── Vector Store (Qdrant)
   └── Data Sources
```

---

## 🚀 Core RAG API

The Core API is responsible for:

- Retrieval logic
- Prompt construction
- LLM inference
- Conversation history

It can be used directly as an API or as a backend for the GUI.

---

## 🖥️ GUI (Quick Testing)

- Lightweight GUI for **fast local testing**
- Depends on the Core RAG API
- No business or RAG logic inside the GUI
- Useful for debugging and experimentation

---

## 🔮 Incoming Features

- **Transformers provider & vLLM provider**
  - Local execution
  - Hugging Face model support
  - Transformers: Windows / Linux, GPU optional
  - vLLM: Best for Ubuntu / Linux production

- **PostgreSQL Data Source**
  - Index relational data into **Qdrant**
  - Enables RAG over structured datasets

---

## ▶️ How to Run

### 1. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / Mac
.venv\Scripts\activate    # Windows
```

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

> `AgnosticRag-Q/requirements.txt` contains all required packages.

---

### 3. Run / Debug with VS Code

VS Code configuration is provided:

```
AgnosticRag-Q/.vscode/launch.json
```

Use **Run** or **Debug** directly from VS Code.

---

### 4. Start the Application

```bash
python main.py
```

- Core API runs on **http://localhost:8000**
- GUI connects to the Core API automatically

---

## 🌐 URLs

- **Swagger UI**: http://localhost:8000/docs
- **Qdrant Dashboard**: http://localhost:6333/dashboard
- **RedisInsight**: http://localhost:5540/

---

## ⚙️ Settings API

```
GET  http://localhost:8000/settings
POST http://localhost:8000/settings
```

---

## 📥 Index Data

```
POST http://localhost:8000/index/build

{
}
```

---

## 📡 Qdrant State

```
GET http://localhost:8000/ping/qdrant
GET http://localhost:8000/ping/qdrantWithInfo
```

---

## ❓ Query API

```
POST http://localhost:8000/query

{
  "query": "who is here Father?",
  "user_id": "local_user88777"
}
```

---

## 📄 License

MIT License

---

## 🤝 Contributions

Contributions and discussions are welcome.
