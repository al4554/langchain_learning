from langserve import RemoteRunnable

# Connect to your running LangServe endpoint
remote_chain = RemoteRunnable("http://127.0.0.1:8000/explain/")

payload = {
    "role": "GenAI Architect",
    "topic": "LangServe",
}

print("--- STREAMING FROM API ---")
for chunk in remote_chain.stream(payload):
    print(chunk, end="", flush=True)
print()