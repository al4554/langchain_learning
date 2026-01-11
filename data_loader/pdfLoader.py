import os
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Initialize loader (uses `pypdf` under the hood)
loader = PyPDFLoader("data/5pages.pdf")

# 2A. Eager loading (loads ALL pages into RAM at once)
docs = loader.load()
print("Total pages loaded:", len(docs))
print("Page 1 metadata:", docs[0].metadata)
# Typical metadata: {'source': 'handbook.pdf', 'page': 0, ...}

# 2B. Lazy loading (memory-safe generator for huge PDFs!)
print("\n--- LAZY LOAD PAGE SIZES ---")
for doc in loader.lazy_load():
    print(f"Page {doc.metadata.get('page', 0)}: {len(doc.page_content)} chars")

# 3. Ask Groq to summarize Page 1
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract the main topic and 3 key points from this PDF page."),
    ("human", "{page_text}"),
])

chain = prompt | llm | StrOutputParser()
print("\n--- PAGE 1 SUMMARY ---\n", chain.invoke({"page_text": docs[0].page_content}))