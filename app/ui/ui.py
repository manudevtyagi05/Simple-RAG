from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, List, Tuple

import streamlit as st
from langchain_core.documents import Document

from app.documents.document_loader import load_document, save_uploaded_file
from app.processors.chunking import chunk_documents
from app.rag.chain import format_context, get_llm
from app.rag.prompt import get_prompt
from app.rag.retriever import get_retriever
from app.vectorstore.store import (
    COLLECTION_NAME,
    PERSIST_DIRECTORY,
    add_documents,
    create_vectorstore,
    get_vectorstore,
)


def _safe_rerun() -> None:
    # Streamlit renamed this API; support both.
    rerun = getattr(st, "rerun", None)
    if callable(rerun):
        rerun()
        return

    experimental_rerun = getattr(st, "experimental_rerun", None)
    if callable(experimental_rerun):
        experimental_rerun()
        return

    raise RuntimeError("No Streamlit rerun function available (expected st.rerun).")


def _persist_path() -> Path:
    return Path(PERSIST_DIRECTORY)


def _has_existing_index() -> bool:
    p = _persist_path()
    return p.exists() and any(p.iterdir())


def _reset_index_on_disk() -> None:
    p = _persist_path()
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)


def _ingest_files(
    uploaded_files: Iterable,
    *,
    chunk_size: int,
    chunk_overlap: int,
    mode: str,
) -> Tuple[int, int]:
    """
    Returns (num_source_docs, num_chunks).
    """
    file_paths: List[str] = []
    for f in uploaded_files:
        file_paths.append(save_uploaded_file(f))

    loaded_docs: List[Document] = []
    for path in file_paths:
        loaded_docs.extend(load_document(path))

    chunks = chunk_documents(
        loaded_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if mode == "replace":
        _reset_index_on_disk()
        create_vectorstore(chunks)
    else:
        vs = get_vectorstore()
        add_documents(vs, chunks)

    return len(loaded_docs), len(chunks)


def _render_sources(docs: List[Document]) -> None:
    if not docs:
        st.info("No sources returned.")
        return

    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        title_bits = []
        if meta.get("file_name"):
            title_bits.append(str(meta["file_name"]))
        if meta.get("page") is not None:
            title_bits.append(f"page {meta['page']}")
        title = " • ".join(title_bits) if title_bits else f"Source {i}"

        with st.expander(f"{i}. {title}", expanded=i <= 1):
            st.caption(
                " • ".join(
                    [
                        bit
                        for bit in [
                            (
                                f"chunk_id: {meta.get('chunk_id')}"
                                if meta.get("chunk_id") is not None
                                else None
                            ),
                            (
                                f"chunk_size: {meta.get('chunk_size')}"
                                if meta.get("chunk_size") is not None
                                else None
                            ),
                            (
                                f"type: {meta.get('file_type')}"
                                if meta.get("file_type")
                                else None
                            ),
                        ]
                        if bit
                    ]
                )
            )
            st.write(d.page_content)


def _answer_question(question: str, *, k: int) -> Tuple[str, List[Document]]:
    retriever = get_retriever(k=k)
    docs = retriever.invoke(question)
    context = format_context(docs)
    prompt = get_prompt()
    llm = get_llm()
    chain = prompt | llm
    resp = chain.invoke({"context": context, "question": question})
    return resp.content, docs


def run() -> None:
    st.set_page_config(
        page_title="Simple RAG",
        page_icon="🔎",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.title("Simple RAG")
    st.caption(f"Chroma: `{COLLECTION_NAME}` • `{PERSIST_DIRECTORY}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.subheader("Index documents")

        if _has_existing_index():
            st.success("Vector index found on disk.")
        else:
            st.warning("No vector index found yet. Upload documents to build one.")

        uploaded = st.file_uploader(
            "Upload files",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )

        chunk_size = st.slider(
            "Chunk size", min_value=200, max_value=2500, value=1000, step=50
        )
        chunk_overlap = st.slider(
            "Chunk overlap", min_value=0, max_value=500, value=200, step=10
        )

        ingest_mode = st.radio(
            "Ingest mode",
            options=["append", "replace"],
            index=0,
            help=(
                "`append` keeps your existing Chroma DB and adds new chunks.\n\n"
                "`replace` deletes the local DB and rebuilds from the uploaded files."
            ),
        )

        col_a, col_b = st.columns(2)
        with col_a:
            ingest_clicked = st.button(
                "Build / Update index", type="primary", use_container_width=True
            )
        with col_b:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                _safe_rerun()

        if ingest_clicked:
            if not uploaded:
                st.error("Please upload at least one document.")
            else:
                with st.spinner("Loading, chunking, and indexing documents..."):
                    n_docs, n_chunks = _ingest_files(
                        uploaded,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        mode=ingest_mode,
                    )
                st.success(f"Indexed {n_docs} loaded docs into {n_chunks} chunks.")

        st.divider()
        top_k = st.slider("Top‑k chunks", min_value=1, max_value=12, value=4, step=1)

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    question = st.chat_input("Ask something about your documents…")
    if question:
        if not _has_existing_index():
            st.error("No index found yet. Upload documents in the sidebar first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving and generating answer..."):
                    answer, docs = _answer_question(question, k=top_k)
                st.markdown(answer)
                with st.expander("Sources", expanded=False):
                    _render_sources(docs)

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.last_sources = docs


if __name__ == "__main__":
    run()
