import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq

load_dotenv(find_dotenv())

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 1. Initialize the upgraded ChatGroq model (no model_kwargs needed now!)
llm_stream = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=4096,
    reasoning_effort="medium",
    reasoning_format="parsed"
)

# 2. Stream token-by-token
# Note: Use a logic puzzle so you can actually watch the <think> block stream live!
prompt = (
    "I have 3 boxes: one has only apples, one has only oranges, and one has both. "
    "All labels are wrong. You pick 1 fruit from 1 box without looking. How do you label all boxes?"
)

final_message = ""

for chunk in llm_stream.stream(prompt):

    # Final answer
    if chunk.content:
        final_message += chunk.content
        print(chunk.content, end="", flush=True)

    # Reasoning (if returned)
    reasoning = chunk.additional_kwargs.get("reasoning_content", "")

    if reasoning:
        print(reasoning, end="", flush=True)

# print("\nSTREAMING COMPLETED", flush=True)
# print("\n------------ FINAL ANSWER ------------",flush = True)

# works with or without the flush = True 
print("\nSTREAMING COMPLETED")
print("\n------------ FINAL ANSWER ------------")
print(final_message)

