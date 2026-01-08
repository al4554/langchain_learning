import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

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

pros_chain = (
    ChatPromptTemplate.from_template("List 2 pros of {tech} in 1 line.")
    | llm
    | StrOutputParser()
)
cons_chain = (
    ChatPromptTemplate.from_template("List 2 cons of {tech} in 1 line.")
    | llm
    | StrOutputParser()
)

analysis_chain = RunnableParallel(pros=pros_chain, cons=cons_chain)

# Returns {"pros": "...", "cons": "..."} — both values are clean strings
print(analysis_chain.invoke({"tech": "Microservices"}))