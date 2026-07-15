from langchain_community.vectorstores import SQLiteVec
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
import os, sqlite3, sqlite_vec

load_dotenv()

ollama_base_url = os.getenv('OLLAMA_BASE_URL')
embedding_model = os.getenv('OLLAMA_EMBEDDING_MODEL')
vector_store_path = os.getenv('VECTOR_STORE_PATH')
vector_table_name = os.getenv('VECTOR_STORE_TABLE_NAME')

_SHARED_CONNECTION = None
_SHARED_STORE = None
_SHARED_EMBEDDINGS = None

def get_vector_db_connection(db_path: str = '../../vec.db') -> sqlite3.Connection:
    """Returns a globally cached SQLite connection, creating it only once."""
    global _SHARED_CONNECTION

    if not _SHARED_CONNECTION:
        _SHARED_CONNECTION = sqlite3.connect(db_path)

        _SHARED_CONNECTION.row_factory = sqlite3.Row

        _SHARED_CONNECTION.enable_load_extension(True)
        sqlite_vec.load(_SHARED_CONNECTION)
        _SHARED_CONNECTION.enable_load_extension(False)

    return _SHARED_CONNECTION

def get_embeddings_instance() -> OllamaEmbeddings:
    """Returns a globally cached OllamaEmbeddings instance."""
    global _SHARED_EMBEDDINGS

    if not _SHARED_EMBEDDINGS:
        _SHARED_EMBEDDINGS = OllamaEmbeddings(model=embedding_model, base_url=ollama_base_url)

    return _SHARED_EMBEDDINGS

def get_retriever_store() -> SQLiteVec:
    """Returns a globally cached search vector store wraper."""
    global _SHARED_STORE
    
    if not _SHARED_STORE:
        connection = get_vector_db_connection(vector_store_path)
        embeddings = get_embeddings_instance()

        _SHARED_STORE = SQLiteVec(
            table=vector_table_name,
            connection=connection,
            embedding=embeddings
        )

    return _SHARED_STORE

def close_vector_db_connectoin():
    """Evicts the cached vector store wrapper & db connection"""
    global _SHARED_CONNECTION, _SHARED_STORE

    if _SHARED_CONNECTION is not None:
        _SHARED_CONNECTION.close()
        _SHARED_CONNECTION = None
        _SHARED_STORE = None
