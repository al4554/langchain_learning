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

# 1. Initialize Store with local 384-dim embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = InMemoryStore(
    index={
        "embed": embeddings,
        "dims": 384,
        "fields": ["data"],
    }
)
checkpointer = InMemorySaver()

# 2. Pre-seed the 3 memory types for user "alok"
user_id = "alok"

# Semantic (Facts / Profile)
store.put((user_id, "profile"), "stack", {"data": "Uses uv, FastAPI, FAISS, and Groq free tier."})
store.put((user_id, "profile"), "food", {"data": "Loves masala dosa for breakfast."})

# Episodic (Past Experiences / Solutions)
store.put(
    (user_id, "episodes"),
    "fix_pydantic_store",
    {"data": "Fixed PydanticInvalidForJsonSchema by removing BaseStore from @tool args and calling get_store()."},
)

# Procedural (Rules for HOW the agent should respond)
store.put(
    (user_id, "instructions"),
    "response_style",
    {"data": "Keep answers under 3 concise sentences. Use Python examples tailored to uv."},
)

# 3. Direct CRUD demo (get & delete — no LLM call needed!)
print("--- DIRECT GET ---")
item = store.get((user_id, "profile"), "stack")
print("Stack:", item.value["data"])

print("\n--- DIRECT DELETE ---")
store.delete((user_id, "profile"), "food")
print("After deleting 'food':", store.get((user_id, "profile"), "food"))  # Prints None

# 4. Dynamic prompt hook: Inject Procedural memory into the system prompt automatically!
def build_prompt(state, config: RunnableConfig):
    uid = config["configurable"]["user_id"]
    # Load procedural rules directly into system prompt on every call
    rules = get_store().get((uid, "instructions"), "response_style")
    rule_text = rules.value["data"] if rules else "Be helpful and concise."
    return [{"role": "system", "content": f"Follow these user rules: {rule_text}"}] + state["messages"]

# 5. Tool to search Episodic & Semantic memory when needed
@tool
def recall_memory(memory_type: str, query: str, config: RunnableConfig) -> str:
    """Search 'profile' (semantic facts) or 'episodes' (past fixes/experiences)."""
    uid = config["configurable"]["user_id"]
    if memory_type not in {"profile", "episodes"}:
        return "Invalid memory_type. Use 'profile' or 'episodes'."
    results = get_store().search((uid, memory_type), query=query, limit=2)
    if not results:
        return f"No relevant memories found in {memory_type}."
    return "\n".join(f"- [{r.key}]: {r.value['data']}" for r in results)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

agent = create_react_agent(
    model=llm,
    tools=[recall_memory],
    prompt=build_prompt,       # Injects procedural memory automatically
    checkpointer=checkpointer,
    store=store,
)

# 6. Test in a brand-new thread!
cfg = {"configurable": {"thread_id": "lesson_2_thread", "user_id": "alok"}}
res = agent.invoke(
    {"messages": [{"role": "user", "content": "How did we fix the Pydantic BaseStore tool error last time?"}]},
    cfg,
)
print("\n--- AGENT REPLY ---")
print(res["messages"][-1].content)