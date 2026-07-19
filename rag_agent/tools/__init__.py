from .embed import embed_pdf_tool
from .search import retriever_tool

tools = [retriever_tool]

toolDict = {tool.name: tool for tool in tools}