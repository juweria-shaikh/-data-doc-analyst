import time
import streamlit as st
from google import genai
from google.genai import types

# Models are tried in this order. If the first one is busy or out of quota,
# the app automatically tries the next one.
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
EMBED_MODEL = "gemini-embedding-001"

@st.cache_resource
def get_client():
    return genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=60000),
    )

def ask_llm(prompt):
    """Send a prompt to Gemini and return the answer as text."""
    client = get_client()
    last_error = None
    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model, contents=prompt
            )
            return response.text or ""
        except Exception as e:
            last_error = e
            text = str(e)
            retry_words = ["429", "503", "404", "RESOURCE_EXHAUSTED","UNAVAILABLE", "NOT_FOUND"]
            if any(word in text for word in retry_words):
                continue # try the next model
            raise
    raise last_error
def embed_texts(texts, task="RETRIEVAL_DOCUMENT", batch_size=50):
    """Turn a list of texts into a list of number-vectors (embeddings)."""
    client = get_client()
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task),
        )
        vectors.extend(e.values for e in result.embeddings)
        time.sleep(0.5) # small pause to stay within rate limits
    return vectors
