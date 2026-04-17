from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def clean_text(text: str) -> str:
    """
    Basic text cleanup for RAG.
    Keeps paragraph structure but removes noise.
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", " ")

    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse too many blank lines
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")

    # Collapse repeated spaces
    while "  " in text:
        text = text.replace("  ", " ")

    return text.strip()


def add_metadata(docs: List[Document], file_path: str) -> List[Document]:
    """
    Add common metadata to all loaded documents.
    """
    path = Path(file_path)

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata["file_name"] = path.name
        doc.metadata["file_stem"] = path.stem
        doc.metadata["file_type"] = path.suffix.lower().lstrip(".")
        doc.metadata["source"] = str(path)

    return docs


def load_pdf(file_path: str) -> List[Document]:
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    return add_metadata(docs, file_path)


def load_txt(file_path: str) -> List[Document]:
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    return add_metadata(docs, file_path)


def load_docx(file_path: str) -> List[Document]:
    loader = Docx2txtLoader(file_path)
    docs = loader.load()
    return add_metadata(docs, file_path)


def load_document(file_path: str) -> List[Document]:
    """
    Detect file type and load it with the right loader.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    elif ext == ".docx":
        return load_docx(file_path)

    raise ValueError(f"Unsupported file type: {ext}")


def save_uploaded_file(uploaded_file, upload_dir: str = "data/uploads") -> str:
    """
    Save Streamlit uploaded file to disk and return the saved path.
    """
    upload_path = Path(upload_dir)
    upload_path.mkdir(parents=True, exist_ok=True)

    unique_name = uploaded_file.name
    file_path = upload_path / unique_name

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return str(file_path)
