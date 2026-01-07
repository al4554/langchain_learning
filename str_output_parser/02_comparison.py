from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Simulated output from Step 1's LLM
fake_llm_output = AIMessage(
    content="Indexing creates a B-Tree lookup structure for faster reads.",
    response_metadata={"token_usage": {"total_tokens": 98}, "model_name": "openai/gpt-oss-120b"},
    id="run-abc-123",
)

prompt2 = ChatPromptTemplate.from_template("Summarize in 5 words:\n{explanation}")

# 1. WITHOUT StrOutputParser (Polluted prompt!)
bad_prompt = prompt2.invoke({"explanation": fake_llm_output})
print("--- WITHOUT StrOutputParser ---")
print(bad_prompt.to_string())

# 2. WITH StrOutputParser (Clean glue!)
clean_text = StrOutputParser().invoke(fake_llm_output)
good_prompt = prompt2.invoke({"explanation": clean_text})
print("\n--- WITH StrOutputParser ---")
print(good_prompt.to_string())