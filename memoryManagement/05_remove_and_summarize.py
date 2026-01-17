# User Message
#      │
#      ▼
# [call_model] ──(if messages > 6)──► [summarize_conversation] ──► END
#      │                                       │
#      └──(otherwise)──► END                   ▼
#                                  1. Compress old turns into `summary`
#                                  2. Return `RemoveMessage` for old turns
#                                  3. Keep only the last 2 messages verbatim

import os
from typing import Literal
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

# 1. Extend MessagesState with a running `summary` field
class State(MessagesState):
    summary: str

# 2. Node A: Call Groq using (optional summary + recent messages)
def call_model(state: State):
    summary = state.get("summary", "")
    if summary:
        system_msg = SystemMessage(
            content=f"Summary of earlier conversation:\n{summary}"
        )
        messages = [system_msg] + state["messages"]
    else:
        messages = state["messages"]

    response = llm.invoke(messages)
    return {"messages": [response]}

# 3. Node B: Compress old messages & delete them with RemoveMessage
def summarize_conversation(state: State):
    summary = state.get("summary", "")

    if summary:
        prompt_text = (
            f"This is the existing summary of the conversation:\n{summary}\n\n"
            "Extend the summary by incorporating the new messages above. "
            "Keep it crisp and factual (under 4 sentences)."
        )
    else:
        prompt_text = (
            "Create a crisp, factual summary of the conversation above "
            "(under 4 sentences)."
        )

    messages_to_summarize = state["messages"] + [HumanMessage(content=prompt_text)]
    summary_response = llm.invoke(messages_to_summarize)

    # Delete all messages EXCEPT the last 2 (latest user + AI turn)
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]

    return {
        "summary": summary_response.content,
        "messages": delete_messages,
    }

# 4. Conditional edge: only summarize when history exceeds 6 messages
def should_summarize(state: State) -> Literal["summarize_conversation", END]:
    if len(state["messages"]) > 6:
        return "summarize_conversation"
    return END

# 5. Build and compile the graph with a checkpointer
builder = StateGraph(State)
builder.add_node("call_model", call_model)
builder.add_node("summarize_conversation", summarize_conversation)

builder.add_edge(START, "call_model")
builder.add_conditional_edges("call_model", should_summarize)
builder.add_edge("summarize_conversation", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 6. Test it across 4 turns (triggers summarization automatically on turn 4!)
config = {"configurable": {"thread_id": "summary_demo_1"}}

turns = [
    "Hi, I'm Alok and I'm building a FastAPI backend in Python.",
    "I'm using uv for package management and Groq's free tier.",
    "My vector store is FAISS with HuggingFace all-MiniLM-L6-v2 embeddings.",
    "What is my name, backend framework, and vector store?",
]

for i, user_text in enumerate(turns, 1):
    output = graph.invoke({"messages": [HumanMessage(content=user_text)]}, config)
    print(f"\n--- TURN {i} ---")
    print("AI:", output["messages"][-1].content)
    print("Messages in state:", len(output["messages"]))
    if output.get("summary"):
        print("Running Summary:", output["summary"])