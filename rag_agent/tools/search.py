from typing import List
from langchain_core.tools import tool
from ..vectors.store import get_retriever_store

@tool
def retriever_tool(query: str) -> List[str]:
    """This tool retrieves the relevant chunks from the vector database"""

    db = get_retriever_store()
    docs = db.similarity_search(query, k=2)

    return docs