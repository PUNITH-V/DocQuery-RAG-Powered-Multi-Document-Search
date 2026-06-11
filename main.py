from dotenv import load_dotenv
import os 
from loader import load_pdfs
from chunker import chunks
from embeddings import create_vectorstore, load_vectorstore
from retriever import hybrid_search
from ranker import rerank
from generator import generate_answer
from evaluator import evaluate_retrieval

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

docs = load_pdfs("data")
chunk = chunks(docs)

# load or create vectorstore
if os.path.exists("vectorstore"):
    vectorstore = load_vectorstore()
else:
    vectorstore = create_vectorstore(chunk)

# test query
query = "What was the total revenue in 2024?"

# pipeline
hybrid_results = hybrid_search(vectorstore, chunk, query, k=10)
reranked = rerank(query, hybrid_results, top_k=5)
answer = generate_answer(query, reranked)

print("\n=== ANSWER ===")
print(answer)
print("\n=== SOURCES ===")
for doc in reranked:
    print(f"- {doc.metadata.get('source')} | page {doc.metadata.get('page')}")

metrics = evaluate_retrieval(query, reranked, answer)
print("\n=== EVALUATION ===")
for key, value in metrics.items():
    print(f"{key}: {value}")