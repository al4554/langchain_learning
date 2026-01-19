from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)[cite: 1]

# Lock in `stop` sequences using .bind() — creates a RunnableBinding
llm_with_stop = llm.bind(stop=["\n\n", "DONE"])

prompt = ChatPromptTemplate.from_template("List 3 uses of {topic}, one per line, then say DONE.")
chain = prompt | llm_with_stop | StrOutputParser()

print(chain.invoke({"topic": "Docker"}))