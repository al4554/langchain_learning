# 2nd representaion type 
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
from pprint import pprint 

load_dotenv(find_dotenv())

# ---------------------------------------------------------
# REPRESENTATION 2: Explicit MessagePromptTemplate Classes
# Best when loading prompt strings from external YAML/JSON files or strict typing
# ---------------------------------------------------------
prompt_classes = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "You are a {role}. Keep answers under 3 sentences."
    ),
    HumanMessagePromptTemplate.from_template(
        "Give me a quick tip about {topic}."
    ),
    AIMessagePromptTemplate.from_template(
        "Sure! Here is a practical tip on {topic}:"
    ),
    HumanMessagePromptTemplate.from_template(
        "Make sure it applies to {environment}."
    ),
])

# --- Inspecting the output ---
sample_inputs = {
    "role": "DevOps Engineer",
    "topic": "Docker",
    "environment": "production",
}

print("2. Class Prompt Messages:")

# preety print module of python
pprint(
    prompt_classes.invoke(sample_inputs).to_messages(),
    width=50,
    sort_dicts=False
)
