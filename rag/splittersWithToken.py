from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)
from transformers import AutoTokenizer

sample_text = """# RAG Chunking
Token-based splitting ensures your chunks fit cleanly inside an LLM or embedding model's token limit.

In plain English, 1 token is ~4 characters, but code and JSON pack way more tokens per character!"""

# ---------------------------------------------------------
# 1. BEST DEFAULT: RecursiveCharacterTextSplitter + tiktoken
# Splits on paragraphs/lines/spaces, measures in tokens!
# ---------------------------------------------------------
tiktoken_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",  # or model_name="gpt-4o"
    chunk_size=30,                # Max 30 TOKENS (not characters!)
    chunk_overlap=5,              # 5 tokens of overlap
)
print("--- 1. Recursive + tiktoken ---")
for i, c in enumerate(tiktoken_splitter.split_text(sample_text)):
    print(f"Chunk {i}: {c!r}")

# ---------------------------------------------------------
# 2. RAW TokenTextSplitter (no paragraph awareness)
# Encodes to tokens -> slices -> decodes back
# ---------------------------------------------------------
raw_token_splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=30,
    chunk_overlap=5,
)
print("\n--- 2. Raw TokenTextSplitter ---")
for i, c in enumerate(raw_token_splitter.split_text(sample_text)):
    print(f"Chunk {i}: {c!r}")

# ---------------------------------------------------------
# 3. EXACT MATCH for your local MiniLM embedding model!
# Uses HuggingFace's tokenizer instead of OpenAI's tiktoken
# ---------------------------------------------------------
hf_tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
hf_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    hf_tokenizer,
    chunk_size=30,
    chunk_overlap=5,
)
print("\n--- 3. Recursive + HuggingFace MiniLM Tokenizer ---")
for i, c in enumerate(hf_splitter.split_text(sample_text)):
    print(f"Chunk {i}: {c!r}")