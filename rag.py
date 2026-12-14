import numpy as np
from pypdf import PdfReader

from llm import ask_llm, embed_texts


def read_pdf(file):
    """Return a list of {'page': number, 'text': text} for each page."""
    reader = PdfReader(file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": number, "text": text})
    return pages


def chunk_pages(pages, source_name, chunk_size=1000, overlap=150):
    """Cut each page into overlapping pieces of about chunk_size characters."""
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "source": source_name,
                    "page": page["page"],
                })
            start += chunk_size - overlap
    return chunks


def build_index(chunks):
    """Embed every chunk and return a matrix (one row per chunk)."""
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts, task="RETRIEVAL_DOCUMENT")
    matrix = np.array(vectors, dtype="float32")
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix


def search(question, chunks, matrix, top_k=4):
    """Return the top_k chunks most similar to the question."""
    query = embed_texts([question], task="RETRIEVAL_QUERY")[0]
    query = np.array(query, dtype="float32")
    query = query / np.linalg.norm(query)
    scores = matrix @ query  # cosine similarity (vectors are normalised)
    best = np.argsort(scores)[::-1][:top_k]
    return [dict(chunks[i], score=float(scores[i])) for i in best]


def answer_from_docs(question, hits):
    """Ask the model to answer using only the retrieved chunks."""
    parts = []
    for number, hit in enumerate(hits, start=1):
        label = "[Source " + str(number) + ": " + hit["source"]
        label += ", page " + str(hit["page"]) + "]"
        parts.append(label + "\n" + hit["text"])
    context = "\n\n".join(parts)
    prompt = (
        "Answer the question using ONLY the context below.\n"
        "After each fact, cite its source like [1] or [2].\n"
        "If the answer is not in the context, reply exactly: "
        "I could not find this in the document.\n\n"
        "Context:\n" + context + "\n\n"
        "Question: " + question
    )
    return ask_llm(prompt)