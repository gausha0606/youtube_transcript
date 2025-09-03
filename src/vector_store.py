from langchain_openai import OpenAIEmbeddings
import re
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
import streamlit as st
from dotenv import load_dotenv
load_dotenv()


embeddings = OpenAIEmbeddings()
vector_store = None

def build_vector_store(chunks: list[str],video_id: str):
    """Build a Chroma vector store from transcript chunks."""
    docs = [Document(page_content=chunk) for chunk in chunks]
    store = Chroma(
        collection_name=f"youtube_transcript_{video_id}",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )
    store.add_documents(docs)
    return store



def retrieve_relevant_chunks(query: str, k=3):
    store = st.session_state.get("vector_store")
    if not store:
        return []
    docs = store.similarity_search(query, k=k)
    return [d.page_content for d in docs]