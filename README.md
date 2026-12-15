# Agentic Data & Document Analyst

Ask questions about your **CSV data** and **PDF documents** in plain English.
The app writes and runs Python (pandas) code to answer data questions, and
uses vector search (RAG) to answer document questions with source citations.

**Live demo:** https://data-doc-analyst.streamlit.app/

![Demo](docs/demo.gif)

## Features
- **Data questions:** upload a CSV, ask a question, and get an answer, a table
  and a chart. The Python code that produced the result is shown, so you can
  check it.
- **Document questions:** upload a PDF, ask a question, and get an answer with
  page-level source citations. If the answer is not in the document, the app
  says so instead of guessing.
- **Router:** a short LLM call decides whether a question needs data analysis
  or document search. You can also choose the mode manually.
- **Self-correction:** if the generated code fails, the error is sent back to
  the model and the code is retried (up to 3 attempts).
- **Safe execution:** generated code runs on a copy of the data with
  restricted built-ins and a safety filter that blocks imports, file access and
  similar risky code.
- **Quota protection:** per-session question limit, PDF chunk cap, cached PDF
  index and automatic fallback to a second Gemini model.

## How it works
```mermaid
flowchart TD
    A[User question] --> B{Router}
    B -->|Data question| C[Gemini writes pandas code]
    C --> D[Safety check and run code]
    D -->|error| C
    D --> E[Answer + table + chart]
    B -->|Document question| F[Embed the question]
    F --> G[Cosine-similarity search over PDF chunks]
    G --> H[Gemini answers using only the retrieved chunks]
    H --> I[Answer + page citations]
```

**Data path:** the app sends Gemini the column names, the first 5 rows and
strict rules. Gemini returns pandas code, which runs on a copy of the data.

**Document path:** the PDF text is cut into overlapping chunks of about 1000
characters, each chunk is turned into an embedding, and the chunks closest to
the question (cosine similarity, top 4) are given to Gemini to answer using
only that context.

## Tech stack
Python, Streamlit, pandas, NumPy, Matplotlib, pypdf, Google Gemini API
(google-genai SDK), Gemini embeddings.

## Run it on your computer
1. Install Python 3.10 or newer.
2. Clone the repo and open the folder:
   ```
   git clone https://github.com/juweria-shaikh/data-doc-analyst.git
   cd data-doc-analyst
   ```
3. Create and activate a virtual environment, then install the packages:
   ```
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. Get a free API key from https://aistudio.google.com/api-keys and save it in
   a new file named `.streamlit/secrets.toml`. This file is ignored by Git, so
   your key is never uploaded:
   ```
   GEMINI_API_KEY = "your-key-here"
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```

## Project structure
```
app.py        Streamlit user interface and chat flow
analyst.py    Data analysis agent: code generation, safe execution, retries, router
rag.py        PDF reading, chunking, embeddings, vector search, cited answers
llm.py        Gemini client, model fallback, embeddings helper
```

## Example questions

**CSV (tested with the Superstore sales dataset)**
- How many rows are in the data?
- Show total sales and total profit by region as a bar chart.
- Which 5 sub-categories have the lowest total profit?
- Plot the monthly sales trend.
- What is the average discount for each category?
- How many orders were shipped in each ship mode?
- Which region has declining profit year over year?

**PDF (tested with a sample company policy document)**
- How many days do I have to return a product?
- What are the key rules or steps explained in this document?
- What is the capital of Japan? (not in the document, so the app answers
  that it could not find this in the document)

**Edge case**
- Plot the column xyz (a column that does not exist) gives a clear error
  message instead of crashing.

## Limitations and safety notes
- Generated code runs with restricted built-ins and a blocklist filter. This is
  a basic safeguard for a demo, not a full security sandbox. Do not use it with
  untrusted users or sensitive data.
- Scanned PDFs (images without text) are not supported.
- Vector search finds chunks by meaning, so questions about a specific page
  number (for example "summarize page 1") do not work well.
- The free Gemini tier has rate limits, and Google may use free-tier inputs to
  improve its products. Do not upload confidential files.
- Vector search uses NumPy in memory; for large document collections a vector
  database such as FAISS or Chroma would be the next step.

## Mini evaluation
| Type | Questions tested | Correct |
|------|------------------|---------|
| CSV  | 10               | 8       |
| PDF  | 10               | 10      |
Tested with the Superstore sales dataset and a 6-page sample policy PDF.

## Future improvements
- Support multiple PDFs and Excel files.
- Add conversation memory for follow-up questions.
- Swap the in-memory search for FAISS or Chroma.
- Run generated code in an isolated container.

## Author
Juweria Shaikh - BCA student at Savitribai Phule Pune University (SPPU), Pune.
GitHub: https://github.com/juweria-shaikh
