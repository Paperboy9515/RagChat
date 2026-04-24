"""
╔══════════════════════════════════════════════════════════════╗
║  PDF Parser — Extract text from uploaded PDF files          ║
╠══════════════════════════════════════════════════════════════╣
║  📚 LEARN: PyPDF2 reads PDF files page-by-page and         ║
║  extracts the raw text content. We track which page each    ║
║  piece of text came from so we can show sources later.      ║
╚══════════════════════════════════════════════════════════════╝
"""

from PyPDF2 import PdfReader


def extract_text_from_pdf(pdf_file):
    """
    Extract text from an uploaded PDF file.
    
    Args:
        pdf_file: A file-like object (from Streamlit's file_uploader)
    
    Returns:
        list of dict: Each dict has 'text' and 'page' keys.
                      Example: [{'text': 'Hello world...', 'page': 1}, ...]
    
    📚 LEARN: We extract text page-by-page so that when the chatbot
    answers a question, it can say "Found on page 3" — this builds
    user trust and makes the answer verifiable.
    """
    reader = PdfReader(pdf_file)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()

        # Skip empty pages (e.g., blank pages, image-only pages)
        if text and text.strip():
            pages.append({
                'text': text.strip(),
                'page': i + 1  # 1-indexed for human readability
            })

    return pages


def get_full_text(pages):
    """
    Combine all page texts into a single string.
    Useful for getting a quick overview of document length.
    """
    return '\n\n'.join(p['text'] for p in pages)
