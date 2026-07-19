from langchain_core.tools import tool
from ..vectors.store import get_retriever_store
import json

@tool
def retriever_tool(query: str) -> str:
    """This tool retrieves the relevant chunks from the vector database"""

    db = get_retriever_store()
    docs = db.similarity_search(query, k=2)

    formatted_hits = [
        {'content': d.page_content, 'source': d.metadata.get('source')}
        for d in docs
    ]

    return json.dumps(formatted_hits, ensure_ascii=False)