import os
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from langserve import add_routes
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# Shared LLM (Groq)
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)
parser = StrOutputParser()

# 1. /explain (Your existing LCEL chain)
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior {role}. Keep explanations concise and practical."),
    ("human", "Explain {topic} in 3 crisp bullet points."),
])
explain_chain = explain_prompt | llm | parser

# 2. /translate (Simple text-to-text translation)
translate_prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the user's text into {language}. Return ONLY the translation."),
    ("human", "{text}"),
])
translate_chain = translate_prompt | llm | parser

# 3. /summarize (Two-step sequential chain: Explain -> Condense)
step1_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a backend engineer. Explain concepts clearly."),
    ("human", "Explain {concept} in 2 short paragraphs."),
])
step2_prompt = ChatPromptTemplate.from_messages([
    ("system", "Convert technical text into exactly 3 crisp interview bullet points."),
    ("human", "Text to summarize:\n{explanation}"),
])
two_step_chain = {"explanation": step1_prompt | llm | parser} | step2_prompt | llm | parser

# 4. /pros-cons (RunnableParallel: fires both branches concurrently!)
pros_prompt = ChatPromptTemplate.from_template("List 2 short pros of {topic}.")
cons_prompt = ChatPromptTemplate.from_template("List 2 short cons of {topic}.")
pros_cons_chain = RunnableParallel(
    pros=pros_prompt | llm | parser,
    cons=cons_prompt | llm | parser,
)

# 5. /tech-info (Structured JSON output via Pydantic)
class TechInfo(BaseModel):
    name: str = Field(description="Name of the technology")
    pros: list[str] = Field(description="Two short advantages")
    difficulty: str = Field(description="Beginner, Intermediate, or Advanced")

json_parser = JsonOutputParser(pydantic_object=TechInfo)
tech_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract info about the requested technology.\n{format_instructions}"),
    ("human", "{tech}"),
]).partial(format_instructions=json_parser.get_format_instructions())
tech_info_chain = tech_prompt | llm | json_parser

# Initialize FastAPI app
app = FastAPI(
    title="Groq LangServe Multi-Route API",
    version="1.1",
    description="Serving multiple LCEL chains with LangServe",
)

# Redirect root "/" to Swagger docs (gets rid of the 404 in your logs!)
@app.get("/")
def redirect_root_to_docs():
    return RedirectResponse("/docs")

# Register all 5 routes
add_routes(app, explain_chain, path="/explain")
add_routes(app, translate_chain, path="/translate")
add_routes(app, two_step_chain, path="/summarize")
add_routes(app, pros_cons_chain, path="/pros-cons")
add_routes(app, tech_info_chain, path="/tech-info")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)