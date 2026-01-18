from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)
parser = StrOutputParser()

# 1. RunnableSequence -> just use '|'
joke_prompt = ChatPromptTemplate.from_template("Tell a 1-line joke about {topic}.")
joke_chain = joke_prompt | llm | parser

# 2. RunnableParallel -> just put a plain dict inside '|'
pros_prompt = ChatPromptTemplate.from_template("Give 1 pro of {topic}.")
cons_prompt = ChatPromptTemplate.from_template("Give 1 con of {topic}.")
summary_prompt = ChatPromptTemplate.from_template("Combine:\nPro: {pros}\nCon: {cons}")

parallel_chain = (
    {
        "pros": pros_prompt | llm | parser,
        "cons": cons_prompt | llm | parser,
    }
    | summary_prompt
    | llm
    | parser
)

# 3. RunnableLambda -> just drop a plain Python function or lambda into '|'
def clean_upper(text: str) -> str:
    return text.strip().upper()

formatted_joke_chain = joke_prompt | llm | parser | clean_upper
# Or inline:
# formatted_joke_chain = joke_prompt | llm | parser | (lambda s: s.strip().upper())

print(formatted_joke_chain.invoke({"topic": "Docker"}))