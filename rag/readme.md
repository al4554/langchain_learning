The Complete RAG Pipeline (Architecture) -> 
A RAG pipeline has two distinct phases:
1) Indexing Phase (Offline / One-time): Load Document -> Split into Chunks -> Embed into Vectors -> Save in Vector Store.Retrieval 
2) Generation Phase (Online / Per Query): Embed User Query -> Retrieve Top-k Similar Chunks -> Inject Chunks into Prompt -> Generate Answer with Groq.