# 0 shot -> 0 examples
# 1 shot -> 1 example
#  few-shot -> 2-5+ examples

import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv(find_dotenv())

# 1. Define your curated examples (list of dicts)
examples = [
    {"input": "My app crashed with a 500 error after deploying.", "output": "SEVERITY: HIGH | TEAM: Backend"},
    {"input": "The login button is slightly misaligned on mobile.", "output": "SEVERITY: LOW | TEAM: Frontend"},
    {"input": "Users cannot complete checkout payments.", "output": "SEVERITY: CRITICAL | TEAM: Payments"},
]

# 2. Define how EACH example should be formatted as messages
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# 3. Wrap examples into a FewShotChatMessagePromptTemplate
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 4. Assemble the final prompt: System -> Few-Shot Examples -> Actual User Input
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a support ticket triager. Classify tickets following the exact pattern below."),
    few_shot_prompt,
    ("human", "{input}"),
])

# 5. Connect to Groq + StrOutputParser
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,  # Deterministic output for classification
    max_tokens=512,
    reasoning_effort="low",
    reasoning_format="hidden",
)
prompt_input = {"input": "Database connection pool exhausted in prod."}

parser = StrOutputParser()

chain = final_prompt | llm | parser

print(chain.invoke(prompt_input))
# Expected output format: SEVERITY: CRITICAL | TEAM: Backend (or Infrastructure)