# If you use ChatPromptTemplate(...) directly instead of .from_messages(), you can pass partial_variables as a dictionary:
from langchain_core.prompts import (
    ChatPromptTemplate
)

direct_prompt = ChatPromptTemplate(
    messages=[
        ("system", "Language: {lang}. Tone: {tone}."),
        ("human", "{text}"),
    ],
    input_variables=["text"],
    partial_variables={"lang": "English", "tone": "technical"},
)

print(direct_prompt.invoke({"text": "What time is it?"}).to_string())
