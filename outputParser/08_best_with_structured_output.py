# n real production GenAI apps, prompt-based parsers (SimpleJsonOutputParser, JsonOutputParser, PydanticOutputParser) have one big weakness: they rely on the LLM obeying English text instructions inside {format_instructions}—which still fails occasionally if the model drops a comma or hallucinates an extra key.

# Instead, modern LangChain recommends llm.with_structured_output(Schema), which uses the provider's native tool-calling or JSON schema enforcement at the API level:

import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from pydantic import BaseModel, Field

load_dotenv(find_dotenv())

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",  # Keeps <think> tags out of JSON!
)

class TechInfo(BaseModel):
    name: str = Field(description="Name of the technology")
    pros: list[str] = Field(description="Two short advantages")
    difficulty: str = Field(description="Beginner, Intermediate, or Advanced")

# Modern production approach — no manual format_instructions or parser needed!
structured_llm = llm.with_structured_output(TechInfo)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract structured information about the requested technology."),
    ("human", "{tech}"),
])

modern_chain = prompt | structured_llm
obj = modern_chain.invoke({"tech": "Redis"})
print(type(obj), obj)