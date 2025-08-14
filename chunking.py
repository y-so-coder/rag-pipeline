import os
import re
import uuid
import pdfplumber
import nltk
from typing import List, Literal
from pathlib import Path

nltk.download('punkt')

ChunkType = Literal["text", "table", "image"]

def tokenize_sentences(text: str):
    return nltk.sent_tokenize(text)

def clean_text(text: str):
    text = re.sub(r"\s+", " ", text.strip())
    return text

def detect_type(text: str, table_data: str = None, image: bool = False) -> ChunkType:
    if image:
        return "image"
    if table_data:
        return "table"
    return "text"

def chunk_text(sentences: List[str], chunk_size: int, overlap: int):
    chunks = []
    i = 0
    while i < len(sentences):
        chunk = sentences[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

def parse_pdf(path: str, strategy: str, chunk_size: int, overlap: int):
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            table_data = page.extract_table()
            image_bbox = page.images

            # Positional info if needed
            bbox = page.bbox

            sentences = tokenize_sentences(text)
            split_chunks = chunk_text(sentences, chunk_size, overlap)

            for i, chunk_text_item in enumerate(split_chunks):
                chunk_id = f"page_{page_num+1}_chunk_{i}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "type": detect_type(chunk_text_item, table_data, image=False),
                    "content": chunk_text_item,
                    "raw_text": chunk_text_item,
                    "bbox": bbox,
                    "page_number": page_num + 1
                })

            # Table chunk
            if table_data:
                table_text = "\n".join([" | ".join(row) for row in table_data])
                chunks.append({
                    "chunk_id": f"page_{page_num+1}_table",
                    "type": "table",
                    "content": str(table_data),
                    "raw_text": table_text,
                    "bbox": bbox,
                    "page_number": page_num + 1
                })
    return chunks

def parse_txt_md(path: str, strategy: str, chunk_size: int, overlap: int):
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    raw_text = clean_text(raw_text)
    sentences = tokenize_sentences(raw_text)
    split_chunks = chunk_text(sentences, chunk_size, overlap)

    return [
        {
            "chunk_id": f"chunk_{i}",
            "type": "text",
            "content": chunk,
            "raw_text": chunk,
            "page_number": None
        }
        for i, chunk in enumerate(split_chunks)
    ]

def parse_document(file_path: str, file_type: str, strategy: str = "semantic", chunk_size: int = 5, overlap: int = 2):
    """
    Main function to parse any file and return structured + typed chunks
    """
    if file_type == ".pdf":
        return parse_pdf(file_path, strategy, chunk_size, overlap)
    elif file_type in [".txt", ".md"]:
        return parse_txt_md(file_path, strategy, chunk_size, overlap)
    else:
        raise ValueError("Unsupported file type")
