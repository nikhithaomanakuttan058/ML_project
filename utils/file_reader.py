"""
File readers for .txt and .pdf files.
"""
import io


def read_txt(uploaded_file) -> str:
    """Read text from an uploaded .txt file (Streamlit UploadedFile or file-like)."""
    try:
        raw = uploaded_file.read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)
    except Exception as e:
        return f"[Error reading .txt file: {e}]"


def read_pdf(uploaded_file) -> str:
    """Extract text from all pages of an uploaded PDF file."""
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(uploaded_file.read()))
        pages_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
        if not pages_text:
            return "[No extractable text found in PDF]"
        return "\n\n".join(pages_text)
    except Exception as e:
        return f"[Error reading PDF: {e}]"
