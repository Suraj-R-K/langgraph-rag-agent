# Create vector embeddings from PDF file

# from rag_agent.tools.embed import embed_pdf_tool

# embed_pdf_tool.invoke('FILENAME')


# ================================================================================


# Fetch matching documents from vector store

from rag_agent.tools.search import retriever_tool

query = 'How many dyson sphere candidates were observed by james webb telescope?'
results = retriever_tool.invoke(query)

for doc in results:
    print(f'Content: {doc.page_content}\n')
    print(f'Metadata: {doc.metadata}\n')
