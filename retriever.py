from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
import numpy as np


# -----------------------------
# Semantic Search (Chroma)
# -----------------------------
def get_semantic_results(vectorstore, query, k=10):
    """
    Returns top-k semantically similar documents from Chroma.
    """
    docs_and_scores = vectorstore.similarity_search_with_score(query, k=k)
    
    # Only return documents (ignore scores)
    return [doc for doc, score in docs_and_scores]


# -----------------------------
# BM25 Search
# -----------------------------
def get_bm25_results(chunks, query, k=10):
    """
    Perform BM25 keyword-based retrieval.
    """

    # tokenize documents
    tokenized_docs = [doc.page_content.lower().split() for doc in chunks]

    # build BM25 model
    bm25 = BM25Okapi(tokenized_docs)

    # tokenize query
    query_tokens = query.lower().split()

    # get scores
    scores = bm25.get_scores(query_tokens)

    # top-k indices
    top_k_idx = np.argsort(scores)[::-1][:k]

    # return top documents
    return [chunks[i] for i in top_k_idx]


# -----------------------------
# Reciprocal Rank Fusion
# -----------------------------
def reciprocal_rank_fusion(bm25_docs, semantic_docs, k=60):
    """
    Combine BM25 + semantic results using RRF.
    """
    scores = {}

    # BM25 contribution
    for rank, doc in enumerate(bm25_docs):
        key = doc.page_content
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)

    # Semantic contribution
    for rank, doc in enumerate(semantic_docs):
        key = doc.page_content
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)

    return scores


# -----------------------------
# Hybrid Search
# -----------------------------
def hybrid_search(vectorstore, chunks, query, k=5):
    """
    Combines semantic + BM25 using RRF and returns top-k docs.
    """

    # 1. semantic search
    semantic_docs = get_semantic_results(vectorstore, query, k=10)

    # 2. bm25 search
    bm25_docs = get_bm25_results(chunks, query, k=10)

    # 3. fuse results
    fused_scores = reciprocal_rank_fusion(bm25_docs, semantic_docs)

    # 4. sort by score
    sorted_docs = sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    # replace the return section in hybrid_search:

# create a lookup dict: content → document object
    all_docs = {doc.page_content: doc for doc in semantic_docs + bm25_docs}

# sort by score
    sorted_items = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

# return top-k Document objects (not strings)
    top_docs = [all_docs[content] for content, score in sorted_items[:k] if content in all_docs]

    return top_docs
   