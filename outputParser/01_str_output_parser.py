import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior backend engineer. Be concise."),
    ("human", "Explain {topic} in 2 sentences."),
])

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",  # Keeps internal thinking out of .content
)

parser = StrOutputParser()

chain = prompt | llm | parser

# 1. Invoke returns a plain `str`
text: str = chain.invoke({"topic": "Connection Pooling"})
print(type(text), "->", text)

# 2. Stream yields plain `str` chunks directly
for chunk in chain.stream({"topic": "Consistent Hashing"}):
    print(chunk, end="", flush=True)