from typing import Annotated,TypedDict
from langgraph.graph.message import add_messages
from langchain_core.prompts.chat import ChatPromptTemplate,MessagesPlaceholder
from langgraph.graph import StateGraph,START,END
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from .vector_store import retrieve_relevant_chunks
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

class State (TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context_chunks: list[str]

llm =  ChatOpenAI()

prompt= ChatPromptTemplate.from_messages([("system","You are an assistant that answers questions about a YouTube video using provided chunks"),
                                           MessagesPlaceholder("messages"),
                                           ("system","Video context:\n{chunk}")                                        
                                           ]
                                         )

def chat_node (state:State)->dict:
    last= state ["messages"][-1]
    query=last.content if isinstance(last, HumanMessage) else str(last)

        # Retrieve top-k chunks instead of iterating all
    relevant_chunks = retrieve_relevant_chunks(query, k=3)
    context_text = "\n\n".join(relevant_chunks)

    response_prompt = prompt.invoke({"messages": state["messages"], "chunk": context_text})
    ai_msg = llm.invoke(response_prompt)
    return {"messages": [ai_msg]}

graph_builder= StateGraph(State)

graph_builder.add_node("chat_node",chat_node)
graph_builder.add_edge(START,"chat_node")
graph_builder.add_edge("chat_node",END)

memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)
