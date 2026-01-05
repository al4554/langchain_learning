import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Prompt with system role, optional chat history, and latest question
architect_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Keep answers under 3 sentences."),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{latest_question}"),
])

# 2. Input dictionary matching all prompt variables
sample_input = {
    "role": "DevOps Engineer",
    "chat_history": [
        HumanMessage(content="What is a container?"),
        AIMessage(content="A lightweight, isolated runtime package for an application."),
        HumanMessage(content="My name is Alok"),
    ],
    "latest_question": "How is it different from a VM and what is my name?",
}

# 3. Groq reasoning model (hidden reasoning so stream outputs clean final answer)
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

# 4. Compose & stream
chain = architect_prompt | llm | StrOutputParser()

for chunk in chain.stream(sample_input):
    print(chunk, end="", flush=True)