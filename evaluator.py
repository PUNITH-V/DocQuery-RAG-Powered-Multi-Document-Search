def evaluate_retrieval(query, reranked_docs, answer):
    return {
        "query": query,
        "num_sources": len(reranked_docs),
        "sources": [
            {
                "file": doc.metadata.get('source'),
                "page": doc.metadata.get('page')
            }
            for doc in reranked_docs
        ],
        "answer_length": len(answer.split()),
        "has_citation": any(
            keyword in answer
            for keyword in ["Source", "source", "page", "Page", ".pdf","document"]
        )
    }

