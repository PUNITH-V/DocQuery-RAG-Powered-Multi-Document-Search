from langchain_community.document_loaders import PyPDFLoader
import os 

def load_pdfs(data_folder):
    all_pages = []

    for names in os.listdir(data_folder):
        if names.endswith(".pdf"):
            filepath = os.path.join(data_folder, names)
            loader = PyPDFLoader(filepath)
            pages = loader.load()
            all_pages.extend(pages)
            print(f"loaded: {names}-{len(pages)} pages")
    return all_pages