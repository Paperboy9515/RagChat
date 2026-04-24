# RAG PDF Chatbot — Interview Preparation Guide (Part 1)

## How to Present This Project in an Interview

---

## 🎯 Your Opening Pitch (30 seconds)

> "I built a Retrieval-Augmented Generation chatbot using Python and Streamlit. Users upload a PDF document, and the system extracts text, splits it into semantic chunks, generates vector embeddings locally using sentence-transformers, and stores them in an in-memory vector store. When the user asks a question, I embed the query, perform cosine similarity search to retrieve the most relevant chunks, and pass them as context to Llama 3.3 70B via Groq's API for answer generation. I also implemented a 3-layer out-of-context detection system — relevance threshold, system prompt guardrailing, and source attribution — so the chatbot refuses to answer when the document doesn't contain relevant information."

---

## 📚 Section 1: What is RAG?

**Interviewer: "Explain RAG to me."**

> RAG stands for Retrieval-Augmented Generation. LLMs are trained on general internet data, so they don't know what's inside a specific private document like a company report or a research paper. If you ask a question about that document, the LLM will either say "I don't know" or worse — hallucinate a wrong answer.
>
> RAG solves this by adding a retrieval step before generation. Instead of asking the LLM directly, we first **search** our document for the most relevant passages, then **inject** those passages into the LLM prompt as context, and finally the LLM **generates** an answer grounded in that context. Think of it as giving the LLM an open-book exam — it gets to look at the relevant pages before answering.

**Interviewer: "How is RAG different from fine-tuning?"**

> Fine-tuning permanently modifies the model's weights by training on your data. It's expensive (GPU hours), time-consuming, and the model can't easily "unlearn" that data. RAG is dynamic — you can swap documents at runtime without retraining. Fine-tuning is better when you need to change the model's behavior or style. RAG is better when you need to ground answers in specific, frequently changing documents.

**Interviewer: "What are the limitations of RAG?"**

> 1. **Retrieval quality is the bottleneck** — if the retrieval step finds the wrong chunks, the LLM gets wrong context and produces wrong answers
> 2. **Doesn't work well with scanned/image PDFs** — you need OCR as a preprocessing step
> 3. **Context window limits** — you can only pass a limited number of chunks
> 4. **No reasoning across the entire document** — only sees 3 chunks, not the full picture
> 5. **Embedding quality matters** — if the embedding model doesn't understand your domain well, retrieval suffers

---

## 🏗️ Section 2: Architecture Walkthrough

**Interviewer: "Walk me through the architecture."**

> The system has two phases: **Ingestion** and **Query**.
>
> **Ingestion Phase** (when user uploads a PDF):
> 1. **PDF Parsing** — PyPDF2 extracts raw text page-by-page, tracking page numbers for source attribution
> 2. **Chunking** — Text is split into 500-character overlapping chunks (50-char overlap) using a sliding window
> 3. **Embedding** — Each chunk is converted to a 384-dimensional vector using the `all-MiniLM-L6-v2` model running locally
> 4. **Storage** — Chunk vectors are stored in an in-memory NumPy array
>
> **Query Phase** (when user asks a question):
> 1. **Query Embedding** — The question is embedded using the same model
> 2. **Retrieval** — Cosine similarity finds the top-3 most relevant chunks
> 3. **Relevance Check** — If best score < 0.3, reject as out-of-context
> 4. **Prompt Augmentation** — Retrieved chunks are injected into the LLM prompt
> 5. **Generation** — Groq API streams the answer token-by-token using Llama 3.3 70B

---

## 🔧 Section 3: Component Deep Dive

### 3.1 PDF Parsing

**Interviewer: "Why PyPDF2? What are the alternatives?"**

> PyPDF2 is lightweight and handles text-based PDFs well. Alternatives include `pdfplumber` (better for tables), `pymupdf/fitz` (best quality, handles images but has C dependencies), and `unstructured` (handles any document type but is very heavy). I chose PyPDF2 because for this use case — text extraction from standard PDFs — it's the simplest and most efficient option.

**Interviewer: "What happens with scanned PDFs?"**

> Scanned PDFs contain images, not text. PyPDF2 returns empty strings for those pages. My code handles this — if no text is extracted, I show an error message. To support scanned PDFs, I would add an OCR layer using `pytesseract` or a cloud OCR API between PDF parsing and chunking.

**Interviewer: "Why do you track page numbers?"**

> Source attribution builds user trust. When the chatbot says "Based on page 3...", the user can go verify the answer in the original document. This is critical in enterprise RAG systems where accuracy matters — think legal documents or medical reports.

---

### 3.2 Text Chunking

**Interviewer: "Why do you need to chunk the text?"**

> Two reasons. First, embedding models work best on short text — if you embed an entire 50-page document as one vector, the meaning gets diluted into a vague average. Short chunks have focused, specific meaning. Second, even though modern LLMs have large context windows, stuffing the entire document into the prompt wastes tokens and degrades answer quality. It's better to retrieve only the 3 most relevant pieces.

**Interviewer: "Explain the overlapping chunks. Why overlap?"**

> Without overlap, important information can be split across chunk boundaries. Imagine the sentence "The capital of France is Paris" gets split right at "France is" / "Paris" — now searching for "capital of France" finds the first chunk but misses the answer "Paris". With a 50-character overlap, the end of chunk N overlaps with the beginning of chunk N+1, so boundary sentences appear in both chunks.

**Interviewer: "How did you choose 500 chars and 50 overlap?"**

> These are industry-standard defaults. 500 characters is roughly 100 words or 3-5 sentences — enough context for the embedding model to capture meaning but specific enough for accurate retrieval. The 50-char overlap (~10 words) covers most sentence boundaries. In production, you'd tune these based on your document type — legal documents might need larger chunks because concepts span multiple paragraphs.

**Interviewer: "What other chunking strategies exist?"**

> 1. **Sentence-based** — split at sentence boundaries (better for natural text)
> 2. **Semantic chunking** — use an LLM to identify topic shifts and split there
> 3. **Recursive character splitting** — try paragraph breaks first, then sentences, then characters (LangChain's default)
> 4. **Document-structure aware** — split by headers, sections, tables
>
> I used fixed-size with overlap because it's simple, predictable, and works well for most documents. Semantic chunking would be better but adds complexity and cost.

---

### 3.3 Embeddings

**Interviewer: "What are embeddings? Explain like I'm a non-technical person."**

> Embeddings convert text into a list of numbers that capture the meaning. Think of it like GPS coordinates for meaning — "happy" and "joyful" have coordinates close together because they mean similar things, while "happy" and "quantum physics" are far apart. The computer can then measure the "distance" between any two pieces of text to find which ones are most similar in meaning.

**Interviewer: "Why all-MiniLM-L6-v2 specifically?"**

> It's the best quality-to-size ratio in the open-source world. Only ~80MB (versus BERT's 400MB+), produces 384-dimensional vectors, runs fast on CPU, and was trained on 1 billion sentence pairs from diverse sources. It scores within 5% of much larger models on semantic similarity benchmarks like STS. For a project that needs to run locally without GPU, it's the gold standard.

**Interviewer: "Why local embeddings instead of an API like OpenAI's?"**

> Three reasons: cost (OpenAI charges per token), latency (no network round-trip), and privacy (document data never leaves the machine). The tradeoff is a one-time ~2GB PyTorch download, but after that it's completely free and offline.

**Interviewer: "What does the 384-dimensional vector actually represent?"**

> Each dimension captures some abstract aspect of meaning — no single dimension has a human-interpretable label like "positivity" or "formality". The model learned these dimensions during training by seeing which texts are similar and which aren't. The key insight is that semantic relationships in language get preserved as geometric relationships in vector space.

**Interviewer: "Why did you use `@st.cache_resource`?"**

> Streamlit reruns the entire Python script on every user interaction — every button click, every chat message. Without caching, the 80MB model would reload every time. `@st.cache_resource` tells Streamlit to load the model once and keep it in memory across all reruns. It's like a singleton pattern specifically for Streamlit's execution model.

---

### 3.4 Vector Store

**Interviewer: "Why build your own vector store instead of using ChromaDB or Pinecone?"**

> For this scale (one PDF, typically 50-500 chunks), NumPy is fast enough and has zero setup. More importantly, building it myself means I understand exactly how vector search works — the normalization, dot product, and ranking. In production with millions of vectors, I'd use FAISS (Facebook's library for billion-scale search), Pinecone (managed cloud service), or ChromaDB (local, easy API).

**Interviewer: "Explain cosine similarity."**

> Cosine similarity measures the angle between two vectors, not the distance. Two vectors pointing in the same direction have cosine similarity of 1.0 (identical meaning), perpendicular vectors have 0.0 (unrelated), and opposite vectors have -1.0. The formula is: dot product divided by the product of magnitudes. I use a normalization trick — normalize all vectors to unit length first, then the dot product alone equals cosine similarity.

**Interviewer: "Why cosine similarity and not Euclidean distance?"**

> Cosine similarity is magnitude-invariant. If document A talks about "revenue" 10 times and document B talks about it once, their embedding magnitudes differ but the direction (meaning) is the same. Cosine similarity catches that they're about the same topic. Euclidean distance would say they're far apart because of the magnitude difference.

**Interviewer: "What is the relevance threshold and why 0.3?"**

> The relevance threshold (0.3) is our first defense against out-of-context questions. If someone uploads a cooking recipe and asks about quantum physics, the best matching chunk will have a very low score (say 0.05). If any chunk scores below 0.3, we don't even call the LLM — we immediately tell the user the document doesn't cover this topic. This saves API calls and prevents hallucination. The 0.3 value is empirically chosen — lower risks false positives (accepting irrelevant matches), higher risks false negatives (rejecting partially relevant content).

---

### 3.5 RAG Chain

**Interviewer: "What is the chain doing?"**

> The chain orchestrates all components into a pipeline: embed the question → search the vector store → check relevance → build the augmented prompt → stream the LLM response. It's the "brain" that decides whether to answer, what context to provide, and how to format the response.

**Interviewer: "Why temperature 0.2?"**

> Temperature controls randomness in the LLM's output. 0.0 always picks the most probable token (deterministic), 1.0 samples randomly (creative). For RAG, I want factual accuracy — the model should pick the most likely correct answer from the context, not be creative. 0.2 gives slight variation to avoid robotic repetition while keeping answers grounded.

**Interviewer: "Why stream the response instead of waiting for the full answer?"**

> Streaming gives immediate feedback. Without it, the user waits 3-5 seconds seeing nothing, which feels broken. With streaming, tokens appear as they're generated (like ChatGPT's typing effect), keeping the user engaged. I implemented this using Python generators — the `query_rag` function yields tokens as they arrive, and the Streamlit UI updates a placeholder element in real-time.

**Interviewer: "How do you handle conversation history?"**

> I include the last 6 messages (3 user-assistant turns) in the LLM prompt. This enables follow-up questions like "What about last year?" after asking about revenue. I limit to 6 messages because more history means more tokens, which is slower and more expensive. For most conversations, 3 turns of context is sufficient.
