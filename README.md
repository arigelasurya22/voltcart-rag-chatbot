# 🛍️ VoltCart Store Support — Grounded RAG Chatbot

A zero-hallucination Retrieval-Augmented Generation (RAG) customer support assistant built with **Python, Pandas, BAAI/bge-small-en-v1.5, ChromaDB, Groq LLMs, and Streamlit**.

## 🏗️ System Workflow
```text
Customer Query
     │
     ▼
BAAI/bge-small-en-v1.5 (Instruction-Prefixed Embedding)
     │
     ▼
ChromaDB Cosine Vector Store ──► Top-K Support Tickets
     │
     ▼
Strict Context-Only Prompt ──► Groq LLM (GPT-OSS / Llama / Qwen)
     │
     ▼
Cited Support Response OR Dataset-Not-Found Refusal