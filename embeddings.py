from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

def create_vectorstore(chunks, persist_dir="vectorstore"):
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    if persist_dir:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            persist_directory=persist_dir
        )
    else:
        # in-memory only — for uploaded files
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding
        )
    return vectorstore

def load_vectorstore(persist_dir ="vectorstore"):
    embedding = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding
    )
    return vectorstore