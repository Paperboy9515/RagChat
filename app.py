"""
╔══════════════════════════════════════════════════════════════╗
║  RAG PDF Chatbot — Streamlit Application                    ║
╠══════════════════════════════════════════════════════════════╣
║  Upload a PDF → Ask questions → Get answers from document   ║
║  Powered by: Groq (LLM) + sentence-transformers (local)    ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from rag.pdf_parser import extract_text_from_pdf
from rag.chunker import chunk_text
from rag.embeddings import embed_texts
from rag.vector_store import VectorStore
from rag.chain import query_rag

# Load environment variables
load_dotenv()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Page Configuration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Custom CSS for Premium Dark Theme
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.25);
    }
    .main-header h1 {
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
    }

    /* Sidebar styling */
    .sidebar-header {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1rem 1.2rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .sidebar-header h3 {
        color: white;
        margin: 0;
        font-weight: 600;
    }

    /* Stats cards */
    .stat-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(102, 126, 234, 0.3);
        padding: 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .stat-card .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-card .stat-label {
        font-size: 0.8rem;
        color: #888;
        margin-top: 0.2rem;
    }

    /* Source chips */
    .source-chip {
        display: inline-block;
        background: linear-gradient(135deg, #1e3a5f, #1a1a2e);
        border: 1px solid rgba(102, 126, 234, 0.4);
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        margin: 0.2rem;
        color: #a8b4ff;
    }

    /* Processing status */
    .processing-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .badge-success {
        background: rgba(46, 213, 115, 0.15);
        color: #2ed573;
        border: 1px solid rgba(46, 213, 115, 0.3);
    }
    .badge-warning {
        background: rgba(255, 165, 2, 0.15);
        color: #ffa502;
        border: 1px solid rgba(255, 165, 2, 0.3);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Chat input styling */
    .stChatInput > div {
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Initialize Session State
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "document_name" not in st.session_state:
    st.session_state.document_name = None
if "document_pages" not in st.session_state:
    st.session_state.document_pages = 0
if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = 0
if "groq_client" not in st.session_state:
    api_key = os.getenv("GROQ_API_KEY")
    if api_key and api_key != "your_groq_api_key_here":
        st.session_state.groq_client = Groq(api_key=api_key)
    else:
        st.session_state.groq_client = None

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Sidebar — PDF Upload & Document Info
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h3>📄 Document Upload</h3>
    </div>
    """, unsafe_allow_html=True)

    # API Key input (if not in .env)
    if not st.session_state.groq_client:
        st.warning("⚠️ Groq API key not found in `.env`")
        api_key_input = st.text_input(
            "Enter Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at https://console.groq.com"
        )
        if api_key_input:
            st.session_state.groq_client = Groq(api_key=api_key_input)
            st.rerun()

    # PDF Upload
    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Upload a PDF to start asking questions about it"
    )

    if uploaded_file:
        # Check if this is a new document
        if uploaded_file.name != st.session_state.document_name:
            with st.spinner("🔄 Processing document..."):
                # Step 1: Extract text
                st.info("📖 Extracting text from PDF...")
                pages = extract_text_from_pdf(uploaded_file)

                if not pages:
                    st.error("❌ No text found in PDF. It may be a scanned/image PDF.")
                else:
                    # Step 2: Chunk text
                    st.info("✂️ Splitting into chunks...")
                    chunks = chunk_text(pages)

                    # Step 3: Generate embeddings
                    st.info("🧠 Generating embeddings (first time may download model)...")
                    chunk_texts = [c['text'] for c in chunks]
                    embeddings = embed_texts(chunk_texts)

                    # Step 4: Store in vector store
                    st.session_state.vector_store.clear()
                    st.session_state.vector_store.add_documents(chunks, embeddings)

                    # Update state
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.document_pages = len(pages)
                    st.session_state.document_chunks = len(chunks)
                    st.session_state.chat_history = []

                    st.success("✅ Document processed!")
                    st.rerun()

    # Document stats
    if st.session_state.document_name:
        st.markdown("---")
        st.markdown(f"**📎 Current Document:**")
        st.markdown(f"`{st.session_state.document_name}`")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{st.session_state.document_pages}</div>
                <div class="stat-label">Pages</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{st.session_state.document_chunks}</div>
                <div class="stat-label">Chunks</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="processing-badge badge-success">
            ✅ Ready to chat
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        if st.button("📄 Upload New Document", use_container_width=True):
            st.session_state.vector_store.clear()
            st.session_state.document_name = None
            st.session_state.document_pages = 0
            st.session_state.document_chunks = 0
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.markdown("""
        <div class="processing-badge badge-warning">
            📤 Upload a PDF to start
        </div>
        """, unsafe_allow_html=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; font-size:0.75rem; color:#666;">
        Built with ❤️ using<br>
        Groq + Sentence Transformers + Streamlit<br>
        <span style="color:#667eea;">100% Free</span>
    </div>
    """, unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main Chat Area
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Header
st.markdown("""
<div class="main-header">
    <h1>📄 RAG PDF Chatbot</h1>
    <p>Upload a document and ask questions — answers grounded in your PDF</p>
</div>
""", unsafe_allow_html=True)

# Check prerequisites
if not st.session_state.groq_client:
    st.info("👈 Enter your Groq API key in the sidebar to get started.")
    st.stop()

if not st.session_state.document_name:
    st.info("👈 Upload a PDF document in the sidebar to start chatting.")
    st.stop()

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

        # Show sources if available
        if msg.get("sources"):
            with st.expander("📎 View Sources", expanded=False):
                for src in msg["sources"]:
                    chunk = src["chunk"]
                    score = src["score"]
                    score_color = "#2ed573" if score >= 0.5 else "#ffa502" if score >= 0.3 else "#ff4757"
                    st.markdown(
                        f'<span class="source-chip">📄 Page {chunk["page"]} '
                        f'| Relevance: <span style="color:{score_color}">{score:.0%}</span></span>',
                        unsafe_allow_html=True
                    )
                    st.caption(chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"])

# Chat input
if prompt := st.chat_input("Ask a question about your document..."):
    # Display user message
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    # Add to history
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    # Generate response
    with st.chat_message("assistant", avatar="🤖"):
        sources = []
        full_response = ""
        response_placeholder = st.empty()

        for event_type, content in query_rag(
            question=prompt,
            vector_store=st.session_state.vector_store,
            groq_client=st.session_state.groq_client,
            chat_history=st.session_state.chat_history
        ):
            if event_type == 'sources':
                sources = content

            elif event_type == 'not_relevant':
                full_response = content
                response_placeholder.markdown(content)

            elif event_type == 'token':
                full_response += content
                response_placeholder.markdown(full_response + "▌")

            elif event_type == 'done':
                response_placeholder.markdown(full_response)

        # Show sources
        if sources:
            with st.expander("📎 View Sources", expanded=False):
                for src in sources:
                    chunk = src["chunk"]
                    score = src["score"]
                    score_color = "#2ed573" if score >= 0.5 else "#ffa502" if score >= 0.3 else "#ff4757"
                    st.markdown(
                        f'<span class="source-chip">📄 Page {chunk["page"]} '
                        f'| Relevance: <span style="color:{score_color}">{score:.0%}</span></span>',
                        unsafe_allow_html=True
                    )
                    st.caption(chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"])

        # Save to history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources
        })
