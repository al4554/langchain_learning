# When should you use which?
# - WebBaseLoader: When you want to scrape website content directly from URLs.
# - UnstructuredHTMLLoader: When you already have HTML files and want more structured extraction.
# there is also wikipedia data loader and all 

import os
os.environ["USER_AGENT"] = "LangChainLearningBot/1.0"

from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

loader = UnstructuredHTMLLoader("data/100-startups.html")
docs = loader.load()

print("Docs loaded:", len(docs))
print("Metadata:", docs[0].metadata)   
print("Content:\n", docs[0].page_content.strip())

# 2. Summarize the webpage with Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=512,
    reasoning_effort="low",
    reasoning_format="hidden",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize the purpose of this webpage in 2 sentences."),
    ("human", "{web_text}"),
])

chain = prompt | llm | StrOutputParser()
print("\n--- WEBPAGE SUMMARY ---\n", chain.invoke({"web_text": docs[0].page_content}))
