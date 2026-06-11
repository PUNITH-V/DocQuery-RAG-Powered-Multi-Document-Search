from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage,SystemMessage
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(
    model = "llama-3.1-8b-instant",
    temperature=0.3
)

def generate_answer(query,reranked_docs):
    context = ""
    for i, doc in enumerate(reranked_docs):
        source = doc.metadata.get('source', 'unknown')
        page = doc.metadata.get('page', 'unknown')
        context += f"\n[Source {i+1}: {source}, Page {page}]\n"
        context += doc.page_content
        context += "\n"

    prompt = f"""
    You are a helpful assistant. Use the following retrieved documents to answer the question.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages)
    return response.content
