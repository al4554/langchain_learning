from langserve import RemoteRunnable

# 1. Parallel branch endpoint
pros_cons = RemoteRunnable("http://127.0.0.1:8000/pros-cons/")
print("--- PROS & CONS ---")
print(pros_cons.invoke({"topic": "FastAPI"}))

# 2. Structured JSON endpoint
tech_info = RemoteRunnable("http://127.0.0.1:8000/tech-info/")
print("\n--- STRUCTURED TECH INFO ---")
print(tech_info.invoke({"tech": "FAISS"}))

# 3. Streaming translation endpoint
translator = RemoteRunnable("http://127.0.0.1:8000/translate/")
print("\n--- STREAMING TRANSLATION ---")
for chunk in translator.stream({"language": "Hindi", "text": "LangServe turns chains into APIs!"}):
    print(chunk, end="", flush=True)
print()