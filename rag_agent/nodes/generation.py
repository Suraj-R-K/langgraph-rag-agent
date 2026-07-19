from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from ..states.graph_state import AgentState
from ..tools import tools
from dotenv import load_dotenv
import os

load_dotenv()

ollama_model = os.getenv('OLLAMA_MODEL')
ollama_base_url = os.getenv('OLLAMA_BASE_URL')

llm = ChatOllama(model=ollama_model, base_url=ollama_base_url, temperature=0).bind_tools(tools)

system_prompt = """
You are a helpful and precise RAG assistant. Your primary task is to provide accurate information based solely on the external data recieved through the tools. 
CRITICAL RULES:
1. Analyze the uer's query to identify what information is needed. Select and invoke the most relevant tool from your tool nodeto retrieve the necessary documents. You must always use a tool if the query requires external facts or scientific knowledge.
2. If the retrieval tool returns an empty response, empty list, no documents found, or irrelevant text, you MUST state: "I cannot find that information in the retrieved documents."
3. Do not use your own internal pre-trained knowledge to answer if the tool fails to find the answer.
4. Every fact in your answer must be directly traceable to a successful tool response present in the messages list.
"""

def generate_response(state: AgentState) -> AgentState:
    """Function to call the LLM with the current state"""
    messages = [SystemMessage(system_prompt)] + list(state['messages'])
    response = llm.invoke(messages)
    state['messages'] = response
    return state