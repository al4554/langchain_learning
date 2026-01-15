The Complete RAG Pipeline (Architecture) -> 
A RAG pipeline has two distinct phases:
1) Indexing Phase (Offline / One-time): Load Document -> Split into Chunks -> Embed into Vectors -> Save in Vector Store.Retrieval 
2) Generation Phase (Online / Per Query): Embed User Query -> Retrieve Top-k Similar Chunks -> Inject Chunks into Prompt -> Generate Answer with Groq.

this is the rag chain ->
and know this  -> used dictionary because u need multiple inputs and also
When you put a dictionary inside an LCEL chain, LangChain automatically converts it into a RunnableParallel.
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

when you do this  -> 
response = rag_chain.invoke(
    "What is machine learning?"
)
print(response)

you get this ->
# 1. Receive question
question = "What is machine learning?"

# 2. Retrieve relevant documents
docs = retriever.invoke(question)

# 3. Format retrieved documents
context = format_docs(docs)

# 4. Construct dictionary
inputs = {
    "context": context,
    "question": question
}

# 5. Format prompt
formatted_prompt = prompt.invoke(inputs)

# 6. Generate response
llm_response = llm.invoke(formatted_prompt)

# 7. Extract plain text
response = StrOutputParser().invoke(llm_response)

What is RunnablePassthrough()?
It simply passes the input forward without modifying it.


# know this llm put limit on tokens not characters
so split on basis of tokens not the characters that is why i have added the splittersWithToken.py also along with splitters.py