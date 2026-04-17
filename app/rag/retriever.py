from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from app.vectorstore.store import get_vectorstore


def get_retriever(k: int = 4):
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve_relevant_chunks(query: str, k: int = 4) -> List[Document]:
    retriever = get_retriever(k=k)
    return retriever.invoke(query)


def retrieve_relevant_chunks_with_batch(queries: List[str], k: int = 4):
    retriever = get_retriever(k=k)
    return retriever.batch(queries)
