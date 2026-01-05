# utils/pdf_utils.py

from PyPDF2 import PdfReader
import re
from io import BytesIO

def extract_text_from_pdf(file_bytes: bytes) -> str:
    text = ""
    pdf_file = BytesIO(file_bytes)  # Convert bytes to file-like object
    reader = PdfReader(pdf_file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

