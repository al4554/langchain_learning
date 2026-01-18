# PydanticOutputParser (Strict Object Validation)
# If you want the output to be an actual validated Pydantic object (so you can access result.name instead of result["name"], and guarantee field types like int or list[str]), use PydanticOutputParser.
import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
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


pydantic_parser = PydanticOutputParser(pydantic_object=TechInfo)

pydantic_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract tech info cleanly.\n{format_instructions}"),
    ("human", "Tell me about {tech}."),
]).partial(format_instructions=pydantic_parser.get_format_instructions())

pydantic_chain = pydantic_prompt | llm | pydantic_parser
obj = pydantic_chain.invoke({"tech": "PostgreSQL"})

print("Type:", type(obj))          # <class '__main__.TechInfo'>
print("Name:", obj.name)           # Dot-notation access!
print("Pros:", obj.pros)