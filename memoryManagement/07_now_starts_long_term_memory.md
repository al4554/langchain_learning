Why Basic store.search(namespace) Breaks at Scale
Earlier, when you called:

Python
items = get_store().search((user_id, "memories"))
it returned every single memory stored for that user. If a user has 5 saved facts, that's fine. If a user has 500 saved facts across 6 months of chats, dumping all 500 into your Groq prompt will:

Blow past your free-tier TPM (Tokens Per Minute) quota.

Distract the LLM with irrelevant details.

Semantic Search fixes this. When you pass an index config with an embedding model to InMemoryStore, LangGraph embeds every saved memory into a vector. Then, when you call store.search(namespace, query="...", limit=2), it returns only the top 2 most relevant memories by meaning—even if the user's question shares zero exact words with the stored memory.