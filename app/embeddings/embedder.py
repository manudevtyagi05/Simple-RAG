from __future__ import annotations

import os
from functools import lru_cache
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEndpointEmbeddings:
    """
    Returns the embedding model.
    Cached so it loads only once.
    """

    return HuggingFaceEndpointEmbeddings(
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN"),
        model=os.getenv("HUGGINGFACE_EMBEDDING_MODEL", DEFAULT_MODEL),
    )
