# (To persist short-term memory to disk across restarts, swap InMemorySaver() with SqliteSaver.from_conn_string("checkpoints.db") from langgraph.checkpoint.sqlite.)

import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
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

# Attach checkpointer for short-term (thread-scoped) memory
checkpointer = InMemorySaver()
agent = create_react_agent(model=llm, tools=[], checkpointer=checkpointer)

# Thread 1
config_1 = {"configurable": {"thread_id": "chat_1"}}
agent.invoke({"messages": [{"role": "user", "content": "Hi, I'm learning LangChain with uv."}]}, config_1)
res_1 = agent.invoke({"messages": [{"role": "user", "content": "What package manager am I using?"}]}, config_1)
print("[Thread 1]:", res_1["messages"][-1].content)

# Thread 2 (different thread_id = no short-term memory from Thread 1)
config_2 = {"configurable": {"thread_id": "chat_2"}}
res_2 = agent.invoke({"messages": [{"role": "user", "content": "What package manager am I using?"}]}, config_2)
print("[Thread 2]:", res_2["messages"][-1].content)