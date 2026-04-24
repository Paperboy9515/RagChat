# 📄 RAG PDF Chatbot

Upload a PDF document and ask questions — get answers grounded in your document content.

Built with Python, Streamlit, Groq (Llama 3.3 70B), and sentence-transformers.

## Features
- 📤 PDF upload with drag-and-drop
- 🧠 Semantic search using local embeddings (no API needed)
- 💬 Streaming chat responses
- 🛡️ 3-layer out-of-context detection
- 📎 Source attribution with relevance scores

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/Chat_bot_RAG.git
cd Chat_bot_RAG
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get a free Groq API key
- Go to https://console.groq.com
- Sign up (free) and create an API key
- Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

### 4. Run the app
```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

> **Note:** First run downloads the embedding model (~80MB). After that it's cached.

## Tech Stack
| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM | Groq API (Llama 3.3 70B) |
| Embeddings | sentence-transformers (local) |
| Vector Search | NumPy cosine similarity |
| PDF Parsing | PyPDF2 |
