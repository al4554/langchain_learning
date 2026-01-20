import os
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI
from langserve import add_routes
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from fastapi.responses import RedirectResponse

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 1. Build your standard LCEL chain (using your Groq setup)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior {role}. Keep explanations concise and practical."),
    ("human", "Explain {topic} in 3 crisp bullet points."),
])

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

chain = prompt | llm | StrOutputParser()

# 2. Initialize FastAPI app
app = FastAPI(
    title="Groq LangServe Demo",
    version="1.0",
    description="Serving an LCEL chain as a REST API with LangServe",
)

# 3. Attach the chain to a route prefix
add_routes(
    app,
    chain,
    path="/explain",
)

@app.get("/")
def redirect_root_to_docs():
    return RedirectResponse("/docs")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

# to check go to http://127.0.0.1:8000/explain/playground/ 
# as only this endpoint is defned as of now or you can directly run the client.py 