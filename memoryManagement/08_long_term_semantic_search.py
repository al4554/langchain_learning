import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.config import get_store

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 1. Free local embedding model (384 dimensions)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Enable semantic search on InMemoryStore by passing `index`
store = InMemoryStore(
    index={
        "embed": embeddings,
        "dims": 384,          # Must match all-MiniLM-L6-v2's output vector size
        "fields": ["data"],   # Which JSON field(s) to embed (use ["$"] for the whole dict)
    }
)
checkpointer = InMemorySaver()

# 3. Tools using get_store() (NO store: BaseStore in signature!)
@tool
def save_user_memory(key: str, fact: str, config: RunnableConfig) -> str:
    """Save a fact or preference about the user to long-term memory."""
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "memories")
    get_store().put(namespace, key, {"data": fact})
    return f"Saved: {key} -> {fact}"

@tool
def search_user_memories(query: str, config: RunnableConfig) -> str:
    """Search the user's long-term memories by meaning and return the top 2 matches."""
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "memories")
    # Semantic search: ranks by cosine similarity, returns only top 2!
    results = get_store().search(namespace, query=query, limit=2)
    if not results:
        return "No relevant memories found."
    return "\n".join(
        f"- [{item.key}] (score={item.score:.2f}): {item.value['data']}"
        for item in results
    )

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

agent = create_react_agent(
    model=llm,
    tools=[save_user_memory, search_user_memories],
    prompt=(
        "You are a helpful assistant with long-term memory. "
        "Save important facts with save_user_memory. "
        "When answering questions about the user, call search_user_memories with a focused query."
    ),
    checkpointer=checkpointer,
    store=store,
)

# --- Session 1: Save 3 different facts ---
cfg_1 = {"configurable": {"thread_id": "s1", "user_id": "alok"}}
agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Please remember these three things: "
                    "I use uv as my Python package manager, "
                    "I love eating masala dosa for breakfast, "
                    "and my favorite vector store is FAISS."
                ),
            }
        ]
    },
    cfg_1,
)

# --- Session 2 (BRAND NEW thread_id): Ask using different wording! ---
cfg_2 = {"configurable": {"thread_id": "s2", "user_id": "alok"}}
res = agent.invoke(
    {"messages": [{"role": "user", "content": "What do I like to eat in the morning?"}]},
    cfg_2,
)
print("[Session 2]:", res["messages"][-1].content)