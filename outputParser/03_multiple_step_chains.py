import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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

# Step 1: Generate technical explanation -> outputs `str`
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "Explain technical concepts clearly in one paragraph."),
    ("human", "Concept: {concept}"),
])
explain_chain = explain_prompt | llm | StrOutputParser()

# Step 2: Take that `str` explanation and turn it into interview questions
quiz_prompt = ChatPromptTemplate.from_messages([
    ("system", "Create 2 tricky interview questions based ONLY on the provided text."),
    ("human", "Source text:\n{explanation}"),
])

# Combine using dictionary mapping (RunnableParallel under the hood)
full_chain = {"explanation": explain_chain} | quiz_prompt | llm | StrOutputParser()

print(full_chain.invoke({"concept": "CAP Theorem"}))