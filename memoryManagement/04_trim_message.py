import os
import sqlite3
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import trim_messages
from langchain_core.messages.utils import count_tokens_approximately

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 1. Connect to a local SQLite database file (check_same_thread=False avoids threading errors)
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

def trim_for_groq(state):
    # Trim the message list before passing it to Groq (does NOT delete from SQLite!)
    trimmed_messages = trim_messages(
        state["messages"],
        strategy="last",
        max_tokens=300,                          # Keep prompt small to protect TPM
        token_counter=count_tokens_approximately, # Fast local estimate (no API call)
        start_on="human",                        # Never start mid-conversation on an AI/tool msg
        include_system=True,                     # Keep system prompt if present
    )
    return trimmed_messages

agent = create_react_agent(
    model=llm,
    tools=[],
    prompt=trim_for_groq,      # Runs right before every LLM call
    checkpointer=checkpointer,
)

# 2. Run a 2-turn conversation on thread "alok_db_test"
config = {"configurable": {"thread_id": "alok_db_test"}}

agent.invoke({"messages": [{"role": "user", "content": "Hi, I'm mastering short-term memory."}]}, config)
agent.invoke({"messages": [{"role": "user", "content": "Give me a 1-sentence tip for debugging it."}]}, config)

# 3. Inspect the CURRENT saved state
state = agent.get_state(config)
print(f"--- TOTAL MESSAGES IN MEMORY: {len(state.values['messages'])} ---")
for msg in state.values["messages"]:
    print(f"[{msg.type.upper()}]: {msg.content}")

# 4. Inspect the FULL checkpoint history (every snapshot saved!)
print("\n--- CHECKPOINT HISTORY (Newest to Oldest) ---")
for snapshot in agent.get_state_history(config):
    print(
        f"Checkpoint ID: {snapshot.config['configurable']['checkpoint_id']} "
        f"| Message count: {len(snapshot.values.get('messages', []))}"
    )