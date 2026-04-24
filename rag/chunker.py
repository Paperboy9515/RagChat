"""
╔══════════════════════════════════════════════════════════════╗
║  Text Chunker — Split documents into overlapping chunks     ║
╠══════════════════════════════════════════════════════════════╣
║  📚 LEARN: LLMs have context limits, and embedding models  ║
║  work best on small text segments. We split the document    ║
║  into ~500 char chunks with 50 char overlap so that no      ║
║  meaning is lost at the boundaries.                         ║
╚══════════════════════════════════════════════════════════════╝
"""


def chunk_text(pages, chunk_size=500, chunk_overlap=50):
    """
    Split page-tracked text into overlapping chunks.
    
    Args:
        pages: List of dicts with 'text' and 'page' keys (from pdf_parser)
        chunk_size: Maximum characters per chunk (default: 500)
        chunk_overlap: Characters of overlap between chunks (default: 50)
    
    Returns:
        list of dict: Each dict has 'text', 'page', and 'chunk_index' keys.
    
    📚 LEARN: Why overlap?
    Imagine the sentence "The capital of France is Paris" gets split right
    at "France is" / "Paris". Without overlap, searching for "capital of 
    France" might miss the answer. Overlap ensures context continuity.
    
    📚 LEARN: Why 500 chars?
    The embedding model (all-MiniLM-L6-v2) works best with short passages.
    Too long = diluted meaning. Too short = not enough context.
    500 chars (~100 words) is a sweet spot for most documents.
    """
    chunks = []
    chunk_index = 0

    for page_data in pages:
        text = page_data['text']
        page_num = page_data['page']

        # Slide a window across the text
        start = 0
        while start < len(text):
            end = start + chunk_size

            # Extract the chunk
            chunk_text_content = text[start:end]

            # Only add non-trivial chunks (more than just whitespace)
            if chunk_text_content.strip():
                chunks.append({
                    'text': chunk_text_content.strip(),
                    'page': page_num,
                    'chunk_index': chunk_index
                })
                chunk_index += 1

            # Move the window forward (with overlap)
            start += chunk_size - chunk_overlap

            # Safety: if overlap >= chunk_size, prevent infinite loop
            if chunk_size - chunk_overlap <= 0:
                break

    return chunks
