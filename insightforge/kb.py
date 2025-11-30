import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import DOCS_DIR, VECTOR_DIR, OPENAI_API_KEY

def build_or_load_kb():
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    if os.path.exists(VECTOR_DIR):
        return FAISS.load_local(VECTOR_DIR, embeddings, allow_dangerous_deserialization=True)

    docs = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)

    for fname in os.listdir(DOCS_DIR):
        if not fname.lower().endswith(".pdf"):
            continue
        loader = PyPDFLoader(os.path.join(DOCS_DIR, fname))
        pdf_docs = loader.load()
        docs.extend(splitter.split_documents(pdf_docs))

    vectordb = FAISS.from_documents(docs, embeddings)
    vectordb.save_local(VECTOR_DIR)
    return vectordb
