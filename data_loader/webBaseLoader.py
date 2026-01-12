import os
os.environ["USER_AGENT"] = "LangChainLearningBot/1.0"

from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Load one or multiple URLs
urls = ["https://docs.langchain.com/oss/javascript/integrations/llms/index"]
loader = WebBaseLoader(web_paths=urls)
docs = loader.load()

print("Docs loaded:", len(docs))
print("Metadata:", docs[0].metadata)   # Includes source URL, title, language if present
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