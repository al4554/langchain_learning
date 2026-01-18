import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import SimpleJsonOutputParser, JsonOutputParser
from pydantic import BaseModel, Field

load_dotenv(find_dotenv())

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",  # Keeps <think> tags out of JSON!
)

# ---------------------------------------------------------
# A. SimpleJsonOutputParser (No Pydantic schema)
# ---------------------------------------------------------
simple_prompt = ChatPromptTemplate.from_messages([
    ("system", "Return ONLY valid JSON with keys 'language' and 'use_case'. No extra text."),
    ("human", "Tell me about {tech}."),
])

simple_chain = simple_prompt | llm | SimpleJsonOutputParser()
print("SimpleJsonOutputParser:", simple_chain.invoke({"tech": "FastAPI"}))
# Output: {'language': 'Python', 'use_case': 'Building high-performance async REST APIs'}

# ---------------------------------------------------------
# B. JsonOutputParser + Pydantic (Injects format instructions)
# ---------------------------------------------------------
class TechInfo(BaseModel):
    name: str = Field(description="Name of the technology")
    pros: list[str] = Field(description="Two short advantages")
    difficulty: str = Field(description="Beginner, Intermediate, or Advanced")

json_parser = JsonOutputParser(pydantic_object=TechInfo)

schema_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the user's question.\n{format_instructions}"),
    ("human", "Summarize {tech}."),
]).partial(format_instructions=json_parser.get_format_instructions())

json_chain = schema_prompt | llm | json_parser
result = json_chain.invoke({"tech": "Docker"})
print("JsonOutputParser (dict):", type(result), result)