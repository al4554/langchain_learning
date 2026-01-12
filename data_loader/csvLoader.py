import os
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Load CSV — each row becomes ONE Document
# source_column sets metadata["source"] to that column's value instead of just the filename
loader = CSVLoader(
    file_path="data/employees.csv",
    encoding="utf-8",
    source_column="name",
)
docs = loader.load()

print("Total rows (Documents):", len(docs))  # 3
for d in docs:
    print("\nMetadata:", d.metadata)
    print("Content:\n", d.page_content)

# 2. Combine all rows into context and query Groq
combined_rows = "\n\n".join(d.page_content for d in docs)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=512,
    reasoning_effort="low",
    reasoning_format="hidden",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer strictly based on the employee CSV records below:\n{records}"),
    ("human", "{question}"),
])

chain = prompt | llm | StrOutputParser()
answer = chain.invoke({
    "records": combined_rows,
    "question": "Who works as a GenAI Engineer and what are their skills?",
})
print("\n--- GROQ ANSWER ---\n", answer)