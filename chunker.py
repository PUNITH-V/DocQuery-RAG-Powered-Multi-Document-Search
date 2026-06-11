from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunks(docs, chunk_size =1000, chunk_overlap = 200):
    splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size , chunk_overlap = chunk_overlap)
    chunky = splitter.split_documents(docs)
    return chunky
 