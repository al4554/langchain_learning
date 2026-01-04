# 1st representaion type 
import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv(find_dotenv())

# ---------------------------------------------------------
# REPRESENTATION 1: Tuple Shorthand (Recommended for 90% of apps)
# Syntax: ("role", "template_string")
# Valid roles: "system", "human" (or "user"), "ai" (or "assistant"), "placeholder"
# ---------------------------------------------------------
prompt_tuples = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Keep answers under 3 sentences."),
    ("human", "Give me a quick tip about {topic}."),
    ("ai", "Sure! Here is a practical tip on {topic}:"),  # Optional: pre-fill assistant turn (few-shot/steering)
    ("human", "Make sure it applies to {environment}."),
])

# --- Inspecting the output ---
sample_inputs = {
    "role": "DevOps Engineer",
    "topic": "Docker",
    "environment": "production",
}

print("1. Tuple Prompt Messages:", prompt_tuples.invoke(sample_inputs).to_messages())

