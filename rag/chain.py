"""
╔══════════════════════════════════════════════════════════════╗
║  RAG Chain — Orchestrate retrieval + generation             ║
╠══════════════════════════════════════════════════════════════╣
║  📚 LEARN: The "chain" connects all RAG components:         ║
║  1. Embed the user's question                               ║
║  2. Search vector store for relevant chunks                  ║
║  3. Check relevance (out-of-context detection)               ║
║  4. Build a prompt with retrieved context                    ║
║  5. Call Groq LLM with streaming                             ║
╚══════════════════════════════════════════════════════════════╝
"""

from groq import Groq
from .embeddings import embed_query

SYSTEM_PROMPT = """You are a helpful document assistant. Answer questions based ONLY on the provided document context.

RULES:
1. ONLY use information from the "DOCUMENT CONTEXT" section to answer.
2. If the context doesn't contain enough information, say: "❌ The uploaded document does not contain information about this topic."
3. Do NOT make up information or use your general knowledge.
4. Be specific and reference which part of the document you're drawing from.
5. Use markdown formatting for readability."""

NOT_RELEVANT_MESSAGE = """⚠️ **I couldn't find relevant information in the uploaded document to answer this question.**

This could mean:
- The document doesn't cover this topic
- Try rephrasing your question
- Make sure you've uploaded the right document

💡 **Tip:** Ask questions specifically related to your uploaded PDF."""


def build_context_prompt(results):
    """Build the context section from search results."""
    parts = []
    for i, r in enumerate(results, 1):
        chunk = r['chunk']
        parts.append(
            f"[Source {i} | Page {chunk['page']} | Relevance: {r['score']:.2f}]\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def query_rag(question, vector_store, groq_client, chat_history=None):
    """
    Execute the full RAG pipeline. Returns a generator yielding:
    - ('sources', results) — retrieved source chunks
    - ('not_relevant', msg) — question not related to document
    - ('token', text) — streamed LLM tokens
    - ('done', full_text) — complete response
    """
    # Step 1: Embed the question
    query_embedding = embed_query(question)

    # Step 2: Search for relevant chunks
    results, is_relevant = vector_store.search(query_embedding, top_k=3)
    yield ('sources', results)

    # Step 3: Relevance check (Layer 1)
    if not is_relevant:
        yield ('not_relevant', NOT_RELEVANT_MESSAGE)
        return

    # Step 4: Build augmented prompt
    context = build_context_prompt(results)
    user_message = f"DOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}\n\nAnswer using ONLY the context above."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for msg in chat_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    # Step 5: Stream from Groq LLM
    stream = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
        stream=True
    )

    full_response = ""
    for chunk in stream:
        token = chunk.choices[0].delta.content
        if token:
            full_response += token
            yield ('token', token)

    yield ('done', full_response)
