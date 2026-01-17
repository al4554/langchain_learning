import os
import sqlite3
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 1. Connect to the SAME SQLite database from Lesson 1
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

agent = create_react_agent(model=llm, tools=[], checkpointer=checkpointer)

config = {"configurable": {"thread_id": "alok_db_test"}}

# 2. Fetch history (newest -> oldest) and find a past checkpoint to jump back to
history = list(agent.get_state_history(config))

# Pick the checkpoint where message count was 4 (end of Turn 2 in your first run)
target_snapshot = None
for snap in history:
    if len(snap.values.get("messages", [])) == 4:
        target_snapshot = snap
        break

if not target_snapshot:
    raise ValueError("Could not find a checkpoint with 4 messages. Run Lesson 1 first.")

past_checkpoint_id = target_snapshot.config["configurable"]["checkpoint_id"]
print(f"Rewinding to Checkpoint ID: {past_checkpoint_id}")
print(f"Messages at that point: {len(target_snapshot.values['messages'])}")

# 3. FORK: Send a brand-new message starting FROM that past checkpoint!
# Notice we include BOTH thread_id AND checkpoint_id in configurable
fork_config = {
    "configurable": {
        "thread_id": "alok_db_test",
        "checkpoint_id": past_checkpoint_id,
    }
}

new_reply = agent.invoke(
    {"messages": [{"role": "user", "content": "Instead of debugging, give me a 1-sentence interview question about checkpointers."}]},
    fork_config,
)

print("\n--- FORKED REPLY (New Branch from Message #4) ---")
print(new_reply["messages"][-1].content)
print(f"Total messages in this new branch: {len(new_reply['messages'])}")

# To go back to the original timeline, you simply stop passing the old checkpoint_id and pass only the thread_id (or pass the specific checkpoint_id of the original timeline's latest snapshot).

# Because time travel in LangGraph is non-destructive, every snapshot from your original run (including message count 8) is still sitting safely inside checkpoints.db.