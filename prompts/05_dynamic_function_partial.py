from langchain_core.prompts import (
    ChatPromptTemplate
)
from datetime import datetime

def get_current_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

time_aware_prompt = ChatPromptTemplate.from_messages([
    ("system", "Current server time: {timestamp}. Answer concisely."),
    ("human", "{query}"),
]).partial(timestamp=get_current_timestamp)  # Notice: pass function reference, NO parentheses ()

# Every invoke() calls get_current_timestamp() dynamically!
print(time_aware_prompt.invoke({"query": "What time is it?"}).to_string())
