import os
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Load the text file
# Always pass encoding="utf-8" on Windows to avoid UnicodeDecodeError
loader = TextLoader("notes.txt", encoding="utf-8")
docs = loader.load()

# 2. Inspect the standardized Document object
print("Type:", type(docs))                 # <class 'list'>
print("Number of docs:", len(docs))        # 1 (entire file = 1 Document)
print("Metadata:", docs[0].metadata)       # {'source': 'notes.txt'}
print("Content preview:\n", docs[0].page_content)

# 3. Feed directly into your Groq LCEL chain
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize the provided text in 2 concise bullet points."),
    ("human", "{text}"),
])

chain = prompt | llm | StrOutputParser()

summary = chain.invoke({"text": docs[0].page_content})
print("\n--- GROQ SUMMARY ---\n", summary)