# 3rd representaion type 
import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv(find_dotenv())

# ---------------------------------------------------------
# REPRESENTATION 3: Dynamic History with MessagesPlaceholder
# Best for chatbots/agents where a list of past messages is injected at runtime
# Note: You can also write ("placeholder", "{chat_history}") in tuple shorthand!
# ---------------------------------------------------------
prompt_with_history = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Keep answers under 3 sentences."),
    MessagesPlaceholder(variable_name="chat_history", optional=True),  # optional=True avoids KeyError if omitted
    ("human", "{latest_question}"),
])

sample_input = {
    "role": "DevOps Engineer",
    "chat_history": [
        HumanMessage(content="What is a container?"),
        AIMessage(content="A lightweight, isolated runtime package for an application."),
    ],
    "latest_question": "How is it different from a VM?",
}

history_output = prompt_with_history.invoke(sample_input)
print("3. History Prompt Messages:", history_output.to_messages())

