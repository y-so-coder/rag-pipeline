from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from typing import List
import os
import uuid
from pathlib import Path
import shutil

from rag_pipeline.chunking import process_documents
from rag_pipeline.query_handler import router as query_router

app = FastAPI(title="RAG Pipeline with Document Upload")

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    chunk_strategy: str = Form(..., description="semantic | hierarchical | custom"),
    chunk_size: int = Form(300, description="Chunk size (tokens or lines based on strategy)"),
    overlap: int = Form(30, description="Overlap between chunks")
):
    doc_ids = []

    for file in files:
        file_id = str(uuid.uuid4())
        file_dir = UPLOAD_DIR / file_id
        file_dir.mkdir(parents=True, exist_ok=True)
        file_path = file_dir / file.filename

        # Save uploaded file
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Call chunking processor (handles type detection + tagging)
        chunks = process_documents(file_path, file_id, chunk_strategy, chunk_size, overlap)

        # Save chunks as JSONL
        chunk_path = file_dir / "chunks.jsonl"
        with open(chunk_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(f"{chunk}\n")

        doc_ids.append({"doc_id": file_id, "filename": file.filename})

    return JSONResponse(content={"uploaded": doc_ids})

@app.get("/docs")
def list_documents():
    docs_list = []
    for doc_folder in UPLOAD_DIR.iterdir():
        if doc_folder.is_dir():
            for file in doc_folder.iterdir():
                if file.name != "chunks.jsonl":
                    docs_list.append({
                        "doc_id": doc_folder.name,
                        "filename": file.name
                    })
    return docs_list

# Mount the query router
app.include_router(query_router)
