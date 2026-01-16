import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.config import get_store

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 1. Initialize both memory tiers
checkpointer = InMemorySaver()   # Short-term: per thread_id
store = InMemoryStore()          # Long-term: shared across all threads

# 2. Define tools — NO `store: BaseStore` in the signature!
# LangGraph injects the active store when you call get_store() inside the tool.
@tool
def save_user_memory(key: str, value: str, config: RunnableConfig) -> str:
    """Save an important fact or preference about the user to long-term memory."""
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "memories")
    get_store().put(namespace, key, {"data": value})
    return f"Saved to long-term memory: {key} = {value}"

@tool
def get_user_memories(config: RunnableConfig) -> str:
    """Retrieve all saved long-term memories for the current user."""
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "memories")
    items = get_store().search(namespace)
    if not items:
        return "No long-term memories found."
    return "\n".join(f"- {item.key}: {item.value['data']}" for item in items)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

# 3. Create agent with BOTH checkpointer (short-term) and store (long-term)
agent = create_react_agent(
    model=llm,
    tools=[save_user_memory, get_user_memories],
    prompt=(
        "You are a helpful assistant. When the user shares personal preferences, "
        "tools, or facts about themselves, call save_user_memory. "
        "When asked what you remember about them across chats, call get_user_memories."
    ),
    checkpointer=checkpointer,
    store=store,
)

# --- Session 1 (thread_id="session_1") ---
cfg_session_1 = {"configurable": {"thread_id": "session_1", "user_id": "alok"}}
r1 = agent.invoke(
    {"messages": [{"role": "user", "content": "Remember that I use uv and Groq's free tier."}]},
    cfg_session_1,
)
print("[Session 1]:", r1["messages"][-1].content)

# --- Session 2 (NEW thread_id="session_2", SAME user_id="alok") ---
cfg_session_2 = {"configurable": {"thread_id": "session_2", "user_id": "alok"}}
r2 = agent.invoke(
    {"messages": [{"role": "user", "content": "What tools do I use?"}]},
    cfg_session_2,
)
print("[Session 2]:", r2["messages"][-1].content)