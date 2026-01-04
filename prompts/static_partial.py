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

base_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {persona}. Format output as {format_style}."),
    ("human", "Explain {concept}."),
])

# Check required variables BEFORE partial
print("Before partial:", base_prompt.input_variables)
# Output: ['concept', 'format_style', 'persona']

# Pre-fill 'persona' and 'format_style'
architect_prompt = base_prompt.partial(
    persona="Principal Cloud Architect",
    format_style="3 numbered bullet points",
)

# Check required variables AFTER partial
print("After partial:", architect_prompt.input_variables)
# Output: ['concept']  <-- Only 'concept' is needed now!
