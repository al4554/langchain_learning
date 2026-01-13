from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Load & Chunk (Steps 1 & 2)
pdf_path = Path(__file__).parent / "5pages.pdf"
docs = PyPDFLoader(str(pdf_path)).load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
chunks = text_splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks.")

# 2. Initialize Free Local Embedding Model (runs on CPU, zero API cost)
# First run will download the ~90MB model weights once and cache them locally.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Quick peek at what an embedding vector actually looks like!
sample_vector = embeddings.embed_query("What is RAG?")
print(f"Embedding dimension: {len(sample_vector)}")
print(f"First 5 numbers: {sample_vector[:5]}")

# 3. Create the FAISS Vector Store from our chunks
vector_store = FAISS.from_documents(chunks, embeddings)

# 4. Save the index to disk so you don't have to re-embed every time!
index_dir = Path(__file__).parent / "faiss_index"
vector_store.save_local(str(index_dir))
print(f"Saved FAISS index to: {index_dir}")

# 5. Test Similarity Search directly (NO LLM yet!)
query = "What is the main topic of this document?"
results = vector_store.similarity_search_with_score(query, k=2)

print(f"\n--- TOP {len(results)} MATCHING CHUNKS FOR: '{query}' ---")
for i, (doc, score) in enumerate(results, 1):
    # Note: In FAISS L2 distance, LOWER score = MORE similar!
    print(f"\nMatch {i} | Score (L2 distance): {score:.4f} | Page: {doc.metadata.get('page', 'N/A')}")
    print(doc.page_content[:300], "...")