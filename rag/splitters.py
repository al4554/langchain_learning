from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    Language,
)

# Load your PDF using pathlib (works from any terminal directory)
pdf_path = Path(__file__).resolve().parent.parent / "data" / "5pages.pdf"
docs = PyPDFLoader(str(pdf_path)).load()

# ---------------------------------------------------------
# 1. RecursiveCharacterTextSplitter (The Standard Default)
# ---------------------------------------------------------
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
chunks = recursive_splitter.split_documents(docs)
print(f"Recursive chunks: {len(chunks)}")
print("Chunk 0 metadata:", chunks[0].metadata)
print("Chunk 0 end:", repr(chunks[0].page_content[-150:]))
print("Chunk 1 start:", repr(chunks[1].page_content[:150]))

# ---------------------------------------------------------
# 2. CharacterTextSplitter (Single Separator)
# ---------------------------------------------------------
char_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=1000,
    chunk_overlap=200,
)
char_chunks = char_splitter.split_documents(docs)
print(f"Character chunks: {len(char_chunks)}")

# ---------------------------------------------------------
# 3. MarkdownHeaderTextSplitter (Preserves Section Titles in Metadata!)
# ---------------------------------------------------------
md_text = """# RAG Architecture
## Indexing
Load documents, split them, and store embeddings in FAISS.
## Retrieval
Embed the user query and fetch the top-k chunks.
"""
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]
md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
md_chunks = md_splitter.split_text(md_text)
print("\nMarkdown chunks:", md_chunks)
# Notice each chunk gets metadata like {'Header 1': 'RAG Architecture', 'Header 2': 'Indexing'}

# ---------------------------------------------------------
# 4. Language-Aware Code Splitter (Python, JS, etc.)
# ---------------------------------------------------------
python_code = """
class VectorStore:
    def add(self, docs):
        pass

def retrieve(query):
    return []
"""
code_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=100,
    chunk_overlap=0,
)
print("\nPython code chunks:", code_splitter.create_documents([python_code]))