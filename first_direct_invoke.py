import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq

load_dotenv(find_dotenv())

# fast fail if key not found
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# Configure specifically for OpenAI's open-weight reasoning model on Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=2048,           # Higher cap needed because reasoning tokens count toward max_tokens
    reasoning_effort="medium", # Controls how hard it "thinks" ("low", "medium", or "high")
    reasoning_format="parsed", # Separates internal thoughts from the final answer cleanly
)

response = llm.invoke("Design a minimal RAG pipeline architecture in 3 bullet points.")

# 1. Final clean answer
print("--- FINAL ANSWER ---")
print(response.content)

# 2. Optional: Inspect the model's hidden reasoning process
reasoning = response.additional_kwargs.get("reasoning_content")
if reasoning:
    print("\n--- MODEL'S THOUGHT PROCESS ---")
    print(reasoning)