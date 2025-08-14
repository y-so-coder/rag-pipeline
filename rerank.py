from rank_bm25 import BM25Okapi
from typing import List
import nltk
nltk.download('punkt')


def bm25_rerank(query: str, chunks: List[dict], top_k: int = 5):
    tokenized_corpus = [nltk.word_tokenize(chunk['content']) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = nltk.word_tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Attach scores to chunks
    for i, score in enumerate(scores):
        chunks[i]['bm25_score'] = float(score)

    # Sort and return top_k
    reranked = sorted(chunks, key=lambda x: x['bm25_score'], reverse=True)
    return reranked[:top_k]
