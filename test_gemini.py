import tomllib
from google import genai

# Read the key from the secrets file (so it is never typed into the code).
with open(".streamlit/secrets.toml", "rb") as f:
    key = tomllib.load(f)["GEMINI_API_KEY"]

client = genai.Client(api_key=key)

print("--- Test 1: text model ---")
for model in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
    try:
        reply = client.models.generate_content(
            model=model, contents="Say hello in one short sentence."
        )
        print(model, "->", reply.text)
    except Exception as e:
        print(model, "FAILED:", e)

print()
print("--- Test 2: embedding model ---")
try:
    result = client.models.embed_content(
        model="gemini-embedding-001", contents=["hello world"]
    )
    print("OK. Embedding size:", len(result.embeddings[0].values))
except Exception as e:
    print("FAILED:", e)

print()
print("--- Models you can use (copy a name into MODELS in llm.py) ---")
try:
    for m in client.models.list():
        name = m.name.replace("models/", "")
        actions = getattr(m, "supported_actions", None) or ["generateContent"]
        if name.startswith("gemini") and "generateContent" in actions:
            print(" ", name)
except Exception as e:
     print("FAILED:", e)
