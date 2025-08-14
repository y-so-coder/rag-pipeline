from fastapi import APIRouter, Request
from pydantic import BaseModel
from rag_pipeline.vector_store import FAISSVectorStore
from rag_pipeline.rerank import bm25_rerank
import requests

router = APIRouter()

vector_db = FAISSVectorStore("data/faiss_index/index.index")
OLLAMA_URL = "http://localhost:11434/api/generate"

class QueryRequest(BaseModel):
    question: str
    document_id: str = None  # if None, search across all docs
    top_k: int = 5
    dense: bool = True
    sparse: bool = False
    rerank: bool = True

@router.post("/query")
def query_pipeline(payload: QueryRequest):
    # Step 1: Retrieve chunks using dense retrieval
    dense_chunks = vector_db.search(payload.question, payload.top_k) if payload.dense else []

    # Step 2: Reranking
    if payload.rerank and payload.sparse:
        reranked = bm25_rerank(payload.question, dense_chunks)
    else:
        reranked = dense_chunks

    # Step 3: Compose prompt
    context = "\n\n".join([chunk['content'] for chunk in reranked])
    full_prompt = f"Answer the question based on the following context:\n\n{context}\n\nQuestion: {payload.question}\nAnswer:"

    # Step 4: Call LLM
    response = requests.post(OLLAMA_URL, json={"model": "llama3", "prompt": full_prompt})
    llm_answer = response.json().get("response", "No answer")

    return {
        "answer": llm_answer.strip(),
        "retrieved_chunks": reranked,
        "rerank_enabled": payload.rerank,
        "prompt": full_prompt
    }
