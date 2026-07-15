from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import SQLiteVec
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..vectors.store import get_vector_db_connection, get_embeddings_instance
from dotenv import load_dotenv
import os

load_dotenv()

vector_store_path = os.getenv('VECTOR_STORE_PATH')
vector_table_name = os.getenv('VECTOR_STORE_TABLE_NAME')

@tool
def embed_pdf_tool(pdf_path: str):
    """
        This tool parses a PDF file and saves its vector embeddings to the SQLite database.
        Args:
            pdf_path: Path of the PDF file
    """

    if not pdf_path or pdf_path.strip() == '':
        raise ValueError('PDF path cannot be empty')
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f'PDF file not found: {pdf_path}')
    
    loader = PyPDFLoader(pdf_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = list(loader.load_and_split(text_splitter))

    connection = get_vector_db_connection(vector_store_path)
    embeddings = get_embeddings_instance()

    SQLiteVec.from_documents(
        documents=docs,
        embedding=embeddings,
        connection=connection,
        db_file=vector_store_path,
        table=vector_table_name
    )

    connection.commit()
    print(f'Successfully embedded and saved {len(docs)} chunks.')