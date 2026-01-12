import os
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Load all .txt files recursively across docs/ and all subfolders
loader = DirectoryLoader(
    path="data/docs",
    glob="**/*.txt",                 # **/* = recursive across all subfolders
    loader_cls=TextLoader,           # Tell DirectoryLoader WHICH loader to run per file
    loader_kwargs={"encoding": "utf-8"},
)

# Use lazy_load() if the folder contains hundreds of files
docs = list(loader.lazy_load())

print("Total documents loaded:", len(docs))
for d in docs:
    print(f"- {d.metadata['source']} ({len(d.page_content)} chars)")

# (Tip: To load all PDFs instead, just change glob="**/*.pdf" and loader_cls=PyPDFLoader)

# 2. Combine content and ask Groq for a cross-document overview
all_text = "\n\n---\n\n".join(
    f"SOURCE: {d.metadata['source']}\n{d.page_content}" for d in docs
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Provide a unified 3-bullet summary across all provided documents, citing filenames."),
    ("human", "{corpus}"),
])

chain = prompt | llm | StrOutputParser()
print("\n--- FOLDER SUMMARY ---\n", chain.invoke({"corpus": all_text}))