import streamlit as st
from loader import load_pdfs
from chunker import chunks as chunk_docs
from embeddings import create_vectorstore
from retriever import hybrid_search
from ranker import rerank
from generator import generate_answer
from evaluator import evaluate_retrieval
import os
import tempfile

st.set_page_config(
    page_title="DocQuery",
    page_icon="🔍",
    layout="wide"
)

st.title("DocQuery — RAG-Powered Multi-Document Search")
st.write("Upload any documents and ask questions across all of them instantly")

# File uploader
uploaded_files = st.file_uploader(
    "Upload PDF files (reports, research papers, legal docs, anything)",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    # Save uploaded files to a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        for uploaded_file in uploaded_files:
            tmp_path = os.path.join(tmp_dir, uploaded_file.name)
            with open(tmp_path, "wb") as f:
                f.write(uploaded_file.getvalue())
        
        # Build the retrieval pipeline
        with st.spinner("Processing documents..."):
            docs = load_pdfs(tmp_dir)
            chunks = chunk_docs(docs)
            vectorstore = create_vectorstore(chunks, persist_dir=None)
        
        st.success(f"Loaded {len(docs)} pages across {len(uploaded_files)} documents")
        
        # Query input (visible after processing)
        query = st.text_input("Ask a question about the uploaded documents")
        
        # Single Search button
        if st.button("Search"):
            if query.strip():
                with st.spinner("Searching..."):
                    # Retrieve, rerank, generate
                    hybrid_results = hybrid_search(vectorstore, chunks, query, k=10)
                    reranked = rerank(query, hybrid_results, top_k=5)
                    answer = generate_answer(query, reranked)
                
                # Layout: answer + sources side by side
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.subheader("Answer")
                    st.write(answer)
                with col2:
                    st.subheader("Sources")
                    for doc in reranked:
                        source_file = os.path.basename(doc.metadata.get('source', ''))
                        st.write(f"📄 {source_file}")
                        st.write(f"Page {doc.metadata.get('page')}")
                
                # Evaluation section (now displayed properly)
                st.subheader("Evaluation")
                metrics = evaluate_retrieval(query, reranked, answer)
                col1, col2, col3 = st.columns(3)
                col1.metric("Sources Retrieved", metrics["num_sources"])
                col2.metric("Answer Words", metrics["answer_length"])
                col3.metric("Has Citation", "✅" if metrics["has_citation"] else "❌")
                # st.json(metrics)  # or st.write(eval_result)
            else:
                st.warning("Please enter a question")
else:
    st.info("Please upload at least one PDF to get started")