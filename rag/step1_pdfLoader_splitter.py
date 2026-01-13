from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load your PDF (Step 1)
pdf_path = Path(__file__).parent / "5pages.pdf"
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()
print(f"Total pages loaded: {len(docs)}")

# 2. Initialize the Text Splitter (Step 2)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,       # Max characters per chunk
    chunk_overlap=200,     # Overlapping characters between adjacent chunks
    add_start_index=True,  # Tracks where each chunk starts inside the original page
)

# 3. Split the loaded Document objects into smaller chunks
chunks = text_splitter.split_documents(docs)
print(f"Total chunks created: {len(chunks)}")

# 4. Inspect the first 2 chunks to see how overlap & metadata work
print("\n--- CHUNK 0 ---")
print("Metadata:", chunks[0].metadata)
print("Length:", len(chunks[0].page_content))
print("Text (last 200 chars):", repr(chunks[0].page_content[-200:]))

print("\n--- CHUNK 1 ---")
print("Metadata:", chunks[1].metadata)
print("Length:", len(chunks[1].page_content))
print("Text (first 200 chars):", repr(chunks[1].page_content[:200]))