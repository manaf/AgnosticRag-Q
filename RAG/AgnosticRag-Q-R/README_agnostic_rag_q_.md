# AgnosticRag-Q

AgnosticRag-Q is a **modular, production-oriented Retrieval-Augmented Generation (RAG) platform** designed with a clean architecture. It provides a **Core RAG API** and a **GUI application** that consumes this backend, allowing you to experiment, extend, and deploy RAG pipelines with multiple LLM providers and data sources.

The project is intentionally **provider-agnostic**, making it easy to switch between LLM backends, vector stores, and data sources without rewriting business logic.

---

## ✨ Key Highlights

- **Core RAG API** built with a clean, extensible architecture
- **Simple GUI for quick testing** that uses the Core API as its backend
- **Pluggable LLM providers** (local and remote)
- **Qdrant-based vector search** with multiple data source options
- **Designed for production** (Linux-first, Windows-friendly for development)

---

## 🧠 Architecture Overview

```
GUI (Web / Desktop)
   ↓
Core RAG API (FastAPI)
   ↓
RAG Engine
   ├── LLM Providers (Transformers, vLLM, Ollama, OpenAI, ...)
   ├── Vector Store (Qdrant)
   └── Data Sources (Files, PostgreSQL, ...)
```

- **Core API**: Handles retrieval, prompt construction, history, and inference.
- **GUI**: Thin client that communicates only with the Core API.
- **Providers**: Swappable components selected via configuration.

---

## 🚀 Core RAG API

The Core API is responsible for:

- Query understanding
- Context retrieval from Qdrant
- Prompt construction
- LLM inference
- Conversation history management

It can be used:
- Directly as an API (FastAPI)
- As a backend for the provided GUI
- As a base for custom applications

---

## 🖥️ GUI Application

The GUI is built on top of the Core API and provides:

- Interactive chat interface
- History-aware conversations
- Easy switching between RAG configurations

The GUI **does not contain RAG logic**; it strictly consumes the Core API.

---

## 🔌 LLM Providers

### Current / Supported

- **Ollama** (local)
- **OpenAI** (remote)
- **Gemini** (remote)

### Incoming Providers (Planned)

- **Transformers Provider**
  - Local execution using Hugging Face Transformers
  - Works on **Windows and Linux**
  - **GPU optional** (CPU-friendly for development)
  - Ideal for experimentation and offline usage

- **vLLM Provider**
  - Local, high-performance inference engine
  - Best suited for **Ubuntu / Linux production environments**
  - Optimized for throughput and scalability

---

## 🧩 Prompt Pipeline

### Current

```
Prompt = Retrieved Context + Conversation History + User Query
```

### Incoming: Rewrite Prompt

- Adds a **query rewriting stage** before retrieval
- The user query is rewritten into a clearer, retrieval-optimized form
- Improves recall and relevance, especially for:
  - Follow-up questions
  - Ambiguous queries
  - Multi-turn conversations

```
User Query
   ↓
Rewrite Prompt
   ↓
Optimized Query
   ↓
Vector Search (Qdrant)
```

---

## 🗄️ Data Sources

### Current

- File-based ingestion
- Vector storage via **Qdrant**

### Incoming: PostgreSQL Data Source

- **PostgreSQL as a structured data source**
- Rows are:
  - Extracted
  - Transformed into embeddings
  - Indexed into **Qdrant**

Use cases:
- Indexing business data
- RAG over relational datasets
- Hybrid structured + unstructured retrieval

---

## 📦 Vector Store

- **Qdrant** is used as the primary vector database
- Supports:
  - Dense vector search
  - Metadata filtering
  - Multi-collection setups

---

## 🛠️ Configuration

The system is configured via:

- Environment variables
- Config files
- Provider-specific settings

This allows you to:
- Switch LLM providers
- Change embedding models
- Toggle rewrite prompt logic
- Select data sources

---

## 🧪 Development vs Production

| Environment | Recommended Setup |
|------------|------------------|
| Windows (Dev) | Transformers / Ollama |
| Linux (Dev) | Transformers / Ollama |
| Linux (Prod) | vLLM + Qdrant + PostgreSQL |

---

## 🧭 Roadmap (Short-Term)

- [ ] Rewrite Prompt stage
- [ ] Transformers provider
- [ ] vLLM provider
- [ ] PostgreSQL data source for Qdrant indexing
- [ ] Memory + history improvements
- [ ] Multi-RAG pipeline support

---

## 📄 License

MIT License

---

## 🤝 Contributions

Contributions, ideas, and discussions are welcome.
This project is focused on **clarity, extensibility, and real-world RAG systems**.

