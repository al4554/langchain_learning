# Lightweight utility when all you need from the model is a simple flat Python list:
import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from pydantic import BaseModel, Field

load_dotenv(find_dotenv())

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",  # Keeps <think> tags out of JSON!
)

list_parser = CommaSeparatedListOutputParser()

list_prompt = ChatPromptTemplate.from_messages([
    ("system", "List 4 items. {format_instructions}"),
    ("human", "Give me 4 {category}."),
]).partial(format_instructions=list_parser.get_format_instructions())

# print(list_parser.get_format_instructions())

list_chain = list_prompt | llm | list_parser
print(list_chain.invoke({"category": "vector databases"}))
# Output: ['FAISS', 'Chroma', 'Pinecone', 'Qdrant']