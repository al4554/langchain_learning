import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Load environment variables
load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 2. Load the saved FAISS index from disk (no re-embedding needed!)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
index_dir = Path(__file__).parent / "faiss_index"

vector_store = FAISS.load_local(
    str(index_dir),
    embeddings,
    allow_dangerous_deserialization=True,
)

# 3. Convert the vector store into a Retriever (fetches top 3 chunks)
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

# 4. Helper to format retrieved Document objects into one string with page citations
def format_docs(docs):
    formatted = []
    for doc in docs:
        page = doc.metadata.get("page", "N/A")
        formatted.append(f"[Page {page}]: {doc.page_content}")
    return "\n\n".join(formatted)

# 5. Grounded RAG Prompt (instructs the model to rely ONLY on retrieved context)
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
        "Always cite the page number (e.g., [Page 2]). "
        "If the answer is not in the context, say: 'I cannot find this in the provided document.'",
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
])

# 6. Groq reasoning model (hidden reasoning keeps streaming output clean)
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,           # 0.0 for factual, grounded RAG answers
    max_tokens=1024,
    reasoning_effort="low",
    reasoning_format="hidden",
)

# 7. Build the LCEL RAG Chain
# When you put a dictionary inside an LCEL chain, LangChain automatically converts it into a RunnableParallel.
# That means both operations receive the same input and execute independently.

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 8. Test it with streaming!
# question = "Summarize the main topic covered in this document."
# something not in my document
question = "tell me about the planet jupiter"
print(f"Question: {question}\n--- ANSWER ---")
for chunk in rag_chain.stream(question):
    print(chunk, end="", flush=True)
print()