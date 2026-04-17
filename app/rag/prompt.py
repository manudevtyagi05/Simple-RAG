from langchain_core.prompts import ChatPromptTemplate


def get_prompt():
    """
    Prompt template for RAG.
    Forces model to answer only from context.
    """
    return ChatPromptTemplate.from_template(
        """
You are an AI assistant. Answer the question ONLY using the provided context.

If the answer is not in the context, say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
    )
