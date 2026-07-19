from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage
from rag_agent.nodes.generation import generate_response
from rag_agent.states.graph_state import AgentState
from rag_agent.tools import tools
from dotenv import load_dotenv
import os

from rag_agent.vectors.store import get_vector_db_connection

load_dotenv()

db_path = os.getenv('VECTOR_STORE_PATH')

# Create Tool node
tool_node = ToolNode(tools)

# Initialize graph
graph = StateGraph(AgentState)

# Add graph nodes
graph.add_node('generator', generate_response)
graph.add_node('tools', tool_node)

# Define graph edges
graph.set_entry_point('generator')
graph.add_conditional_edges('generator', tools_condition)
graph.add_edge('tools', 'generator')

# Add SqliteSaver to store conversation history
memory = SqliteSaver(get_vector_db_connection())
app = graph.compile(checkpointer=memory)

config = {'configurable': {'thread_id': 'SESSION_ID'}}

while True:
    user_input = input("You: ").strip()

    if user_input.lower() in ['exit', 'quit']:
        print("Terminated.")
        break

    if not user_input:
        continue

    input_state = {'messages': [HumanMessage(user_input)]}

    print('\nAgent: ')
    for chunk in app.stream(input_state, config, stream_mode='values'):
        if chunk['messages']:
            last_message = chunk['messages'][-1]

            if last_message.type.lower() == 'ai' and last_message.content:
                print(f'[Streaming Response]: {last_message.content}')

    print('\n' + '='*25 + '\n')