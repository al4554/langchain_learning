import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
    RunnableBranch,
)

load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)
parser = StrOutputParser()

# =========================================================
# 1. RunnableSequence (Explicit form of the '|' operator)
# =========================================================
joke_prompt = ChatPromptTemplate.from_messages([
    ("system", "Write a 1-sentence tech joke about {topic}."),
    ("human", "Go!"),
])
# Same as: joke_chain = joke_prompt | llm | parser
joke_chain = RunnableSequence(joke_prompt, llm, parser)


# =========================================================
# 2. RunnableParallel (Run multiple chains at the same time)
# =========================================================
pros_prompt = ChatPromptTemplate.from_template("List 2 short pros of {topic}.")
cons_prompt = ChatPromptTemplate.from_template("List 2 short cons of {topic}.")

# Both LLM calls fire concurrently on the SAME input dict!
parallel_chain = RunnableParallel(
    pros=pros_prompt | llm | parser,
    cons=cons_prompt | llm | parser,
)

# cannot do this 
# parallel_chain = RunnableParallel(
#     pros=pros_prompt,
#     cons=cons_prompt
# ) | llm | parser
# cannot directly pass the output to llm as the parallel one gives a dictionary u can pass that to a prompt and make it as one string and then pass it to the llm
# Tip: Inside a '|' chain, a plain dict {"pros": ..., "cons": ...}
# is automatically coerced into RunnableParallel!


# =========================================================
# 3. RunnablePassthrough (Keep original input + .assign())
# =========================================================
# Common pattern: keep original keys AND attach a computed key
enrich_chain = RunnablePassthrough.assign(
    word_count=lambda x: len(x["text"].split())
)


# =========================================================
# 4. RunnableLambda (Wrap any Python function into a Runnable)
# =========================================================
def clean_and_uppercase(text: str) -> str:
    return text.strip().upper()

# Now a plain Python function supports .invoke(), .stream(), .batch(), and '|'
format_step = RunnableLambda(clean_and_uppercase)


# =========================================================
# 5. RunnableBranch (Conditional if / elif / else routing)
# =========================================================
code_prompt = ChatPromptTemplate.from_template("Write a minimal Python snippet for: {query}")
concept_prompt = ChatPromptTemplate.from_template("Explain this concept in 2 sentences: {query}")
fallback_prompt = ChatPromptTemplate.from_template("Answer briefly: {query}")

router_chain = RunnableBranch(
    # (condition_function, chain_to_run_if_True)
    (lambda x: "code" in x["query"].lower() or "python" in x["query"].lower(), code_prompt | llm | parser),
    (lambda x: "what is" in x["query"].lower() or "explain" in x["query"].lower(), concept_prompt | llm | parser),
    # Default fallback chain (no condition)
    fallback_prompt | llm | parser,
)


# --- TEST THEM ALL ---
if __name__ == "__main__":
    print("1. RunnableSequence:\n", joke_chain.invoke({"topic": "Docker"}))

    print("\n2. RunnableParallel:")
    res = parallel_chain.invoke({"topic": "FastAPI"})
    print("Pros:", res["pros"])
    print("Cons:", res["cons"])

    print("\n3. RunnablePassthrough.assign:")
    print(enrich_chain.invoke({"text": "Learning LangChain runnables with Groq"}))

    print("\n4. RunnableLambda:")
    print((joke_chain | format_step).invoke({"topic": "Git"}))

    print("\n5. RunnableBranch:")
    print("Code route:\n", router_chain.invoke({"query": "Give me Python code to reverse a list"}))
    print("\nConcept route:\n", router_chain.invoke({"query": "What is a Vector Store?"}))