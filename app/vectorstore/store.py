from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.embeddings.embedder import get_embedding_model

PERSIST_DIRECTORY = "data/chroma_db"
COLLECTION_NAME = "simple_rag"


def get_vectorstore() -> Chroma:
    """
    Load the existing Chroma vector store.
    """
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=get_embedding_model(),
    )


def create_vectorstore(documents: List[Document]) -> Chroma:
    """
    Create a new Chroma vector store from documents.
    """
    Path(PERSIST_DIRECTORY).mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=get_embedding_model(),
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
    )
    return vectorstore


def add_documents(vectorstore: Chroma, documents: List[Document]) -> None:
    """
    Add new documents to an existing vector store.
    """
    vectorstore.add_documents(documents)
