from __future__ import annotations

import os
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from app.rag.retriever import retrieve_relevant_chunks
from app.rag.prompt import get_prompt

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def get_llm():
    """
    HuggingFace LLM setup
    """
    llm = HuggingFaceEndpoint(
        repo_id=os.getenv("HUGGINGFACE_CHAT_MODEL", DEFAULT_MODEL),
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN"),
        temperature=0.3,
        max_new_tokens=512,
    )

    return ChatHuggingFace(llm=llm)


def format_context(docs):
    """
    Convert documents into context string
    """
    return "\n\n".join([doc.page_content for doc in docs])


def generate_answer(query: str):
    """
    Full RAG pipeline:
    query → retrieve → prompt → LLM → answer
    """

    # Step 1: Retrieve
    docs = retrieve_relevant_chunks(query, k=4)

    # Step 2: Format context
    context = format_context(docs)

    # Step 3: Get prompt
    prompt = get_prompt()

    # Step 4: LLM
    llm = get_llm()

    # Step 5: Run
    chain = prompt | llm

    response = chain.invoke({"context": context, "question": query})

    return response.content, docs
