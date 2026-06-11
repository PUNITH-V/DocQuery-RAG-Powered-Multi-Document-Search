# DocQuery — RAG-Powered Multi-Document Q&A

[![Live Demo](https://img.shields.io/badge/Live%20Demo-🚀-brightgreen)](https://docquery-rag-powered-multi-document-search.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Upload any documents — reports, research papers, legal docs, anything — and get instant, cited answers powered by hybrid search + reranking + LLM generation.**

![DocQuery Search Interface](https://github.com/user-attachments/assets/a21a0231-8d71-4e51-b626-2e99d99c2b85)
![DocQuery Answer with Citations](https://github.com/user-attachments/assets/e84f7928-e6c5-433f-9589-6b6610461202)
---

## 🚀 Live Demo

Try it now: [**docquery-rag.streamlit.app**](https://docquery-rag-powered-multi-document-search.streamlit.app/)  
Upload your own PDFs and ask cross‑document questions — no sign‑up required.

---

## ✨ Why DocQuery?

Most “chat with PDF” tools only handle a single file and rely on basic semantic search. DocQuery goes further:

| Feature | Simple RAG | DocQuery |
|--------|------------|----------|
| Multi‑document | ❌ One file at a time | ✅ Ask across multiple files simultaneously |
| Search strategy | Only semantic (embeddings) | **Hybrid** – BM25 + semantic |
| Retrieval quality | No reranking | **Cross‑encoder reranker** on top results |
| Source tracking | Vague references | **Exact file + page citations** |
| Evaluation | None | Built‑in retrieval metrics (sources, citations, etc.) |
| Domain | Fixed to a specific corpus | Works with **any text‑based PDF** |

---

## 🧠 How It Works
```mermaid
flowchart TD
    A([User Query]):::query --> B[Hybrid Search<br/>BM25 + Semantic via ChromaDB]:::retriever
    B -->|Top 10 candidates| C[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]:::reranker
    C -->|Top 5 most relevant| D[LLM Generator<br/>Llama3 via Groq + Citation Builder]:::generator
    D --> E([Answer with inline citations<br/>+ Evaluation metrics]):::answer

    classDef query fill:#e1f5fe,stroke:#0288d1,color:#000
    classDef retriever fill:#fff3e0,stroke:#f57c00,color:#000
    classDef reranker fill:#fce4ec,stroke:#c62828,color:#000
    classDef generator fill:#e8f5e9,stroke:#2e7d32,color:#000
    classDef answer fill:#f3e5f5,stroke:#7b1fa2,color:#000
```

### Why Two‑Stage Retrieval?

- **Hybrid search** catches both exact keyword matches (numbers, dates, legal codes) and conceptual meaning.
- **Reranker** uses full cross‑attention between query & document to precisely order the best chunks — fast enough because it only sees 10 candidates, not the whole corpus.

### Why It Works on Any Document

DocQuery makes no assumptions about document content. The pipeline is domain‑agnostic: financial reports, research papers, legal contracts, technical manuals, lecture notes — as long as the PDF is text‑based, it works.

---

## 📁 Project Structure
```mermaid
flowchart TD
    Root["📁 docquery/"]
    Root --> F1["app.py<br/>Streamlit frontend"]
    Root --> F2["loader.py<br/>PDF loader"]
    Root --> F3["chunker.py<br/>Text splitting"]
    Root --> F4["embeddings.py<br/>ChromaDB vectorstore"]
    Root --> F5["retriever.py<br/>Hybrid search"]
    Root --> F6["reranker.py<br/>Cross‑encoder reranking"]
    Root --> F7["generator.py<br/>Answer generation"]
    Root --> F8["evaluator.py<br/>Retrieval evaluation"]
    Root --> F9["main.py<br/>CLI pipeline"]
    Root --> D1["📁 data/<br/>(PDFs, git‑ignored)"]
    Root --> D2["📁 vectorstore/<br/>(persisted, git‑ignored)"]
    Root --> F10["requirements.txt"]
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Orchestration** | LangChain |
| **Vector DB** | ChromaDB |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace) |
| **Keyword Search** | BM25 (`rank_bm25`) |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **LLM** | Llama3 via Groq |
| **UI** | Streamlit |

---

## 🛠️ Setup & Run Locally

1. **Clone the repo**
   ```bash
   git clone https://github.com/PUNITH-V/financial-rag.git
   cd financial-rag
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Set your Groq API key**
   ```bash
   export GROQ_API_KEY="your_key_here"
   ```
4.Add your PDFs
  Place any documents in the data/ folder – or simply upload them via the web UI after launch.

5. **Launch the app**
   ```bash
   streamlit run app.py
   ```

## 📊 Evaluation Metrics

After each query, the app displays:

- **Sources retrieved** – number of unique documents used
- **Answer length** – word count of the generated response
- **Citation check** – whether the answer contains source references

In the background the evaluator tracks:
- Exact file names and page numbers of all retrieved chunks
- Presence of keywords like “page”, “source”, or “.pdf” as a basic citation signal

> **Coming soon:** RAGAS integration for faithfulness and answer relevancy.

---

## 🧪 Example Queries (Works on Any PDFs)

These examples were originally tested on financial documents, but the same questions apply to any long‑form reports.

- *“What are the key findings of this report?”*
- *“Compare the conclusions in chapter 3 and chapter 5.”*
- *“What risks are mentioned across all documents?”*
- *“How did revenue change between 2022 and 2023?”*
- *“What is the total budget mentioned in the proposal?”*
- *“Who are the authors / board members listed?”*

The hybrid search ensures that even if a question uses different words than the text, it still finds the right chunk.

---

## 🔍 Key Design Decisions

- **`chunk_size=1000`, `overlap=200`** – Keeps long sentences and tables intact, prevents critical numbers from being split across chunks.
- **`temperature=0.3`** – Low temperature = factual, deterministic answers; crucial when precise figures matter.
- **Persistent vectorstore** – Avoids re‑embedding on every run, making the app snappy even with 1000s of chunks.
- **Multiple file support** – All uploaded PDFs are processed together, enabling cross‑document queries.
- **Cross‑encoder reranker** – Adds ~50ms to the pipeline but dramatically improves answer relevance.

---

## ⚠️ Limitations

- **Text‑only PDFs** – Scanned documents (images) are not supported (would need OCR).
- **No table extraction** – Complex financial tables may be poorly chunked; a table‑aware splitter is on the roadmap.
- **Rate limits** – Free Groq API tier may throttle very large document sets.
- **Evaluation is basic** – Citation detection is heuristic; full RAGAS integration is planned.

---

## 🗺️ Roadmap

- [ ] RAGAS evaluation pipeline (faithfulness, context precision)
- [ ] Table‑aware chunking & improved numeric accuracy
- [ ] Multi‑turn conversation memory
- [ ] Agentic tools (web search, calculator)
- [ ] Support for additional file types (DOCX, TXT, HTML)
- [ ] Docker deployment and easy one‑click cloud install

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you’d like to change.

---

## 👤 Author

**Punith V**  
GenAI Engineer | Building Production-Grade RAG Systems  

- GitHub: [PUNITH-V](https://github.com/PUNITH-V)
- LinkedIn: [LinkedIn](https://www.linkedin.com/in/punith-v1/)
- Live Demo: [docquery-rag.streamlit.app](https://docquery-rag-powered-multi-document-search.streamlit.app/)
- Other Project: [YouTube Summarizer v2](https://youtube-summarizer-v2.streamlit.app)

---

*If DocQuery helped you, consider giving the repo a ⭐!*
