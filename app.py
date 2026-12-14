import io
import pandas as pd
import streamlit as st

from analyst import analyze_data, route_question
from rag import answer_from_docs, build_index, chunk_pages, read_pdf, search

MAX_QUESTIONS = 15  # protects your free quota
MAX_CHUNKS = 150    # protects your free quota

st.set_page_config(
    page_title="Data & Document Analyst",
    page_icon="📊",
    layout="wide",
)
st.title("📊 Agentic Data & Document Analyst")
st.caption("Upload a CSV and/or a PDF, then ask questions in plain English.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "count" not in st.session_state:
    st.session_state.count = 0


def friendly_error(error):
    text = str(error)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return (
            "The AI service is busy or the free limit is used up. "
            "Please wait a minute and try again."
        )
    if "secrets" in text.lower() or "GEMINI_API_KEY" in text:
        return (
            "The API key was not found. Check the file "
            ".streamlit/secrets.toml (or the Secrets box on Streamlit "
            "Cloud)."
        )
    if "API key" in text or "API_KEY" in text or "403" in text:
        return "The API key was rejected. Create a new key in AI Studio."
    return "Something went wrong: " + text


@st.cache_data(show_spinner="Reading and indexing the PDF...")
def index_pdf(pdf_bytes, name):
    pages = read_pdf(io.BytesIO(pdf_bytes))
    chunks = chunk_pages(pages, name)[:MAX_CHUNKS]
    if not chunks:
        return None
    return chunks, build_index(chunks)


def show_message(msg):
    with st.chat_message(msg["role"]):
        if msg.get("route"):
            st.caption("Route: " + msg["route"])
        st.markdown(msg["text"].replace("$", "\\$"))
        if msg.get("table") is not None:
            st.dataframe(msg["table"])
        if msg.get("chart"):
            st.image(msg["chart"])
        if msg.get("code"):
            with st.expander("Show the Python code that was run"):
                st.code(msg["code"], language="python")
        if msg.get("sources"):
            with st.expander("Sources used"):
                for number, hit in enumerate(msg["sources"], start=1):
                    title = (
                        "[" + str(number) + "] " + hit["source"] +
                        ", page " + str(hit["page"]) +
                        " (match score " + str(round(hit["score"], 2)) +
                        ")"
                    )
                    st.markdown("**" + title + "**")
                    st.write(hit["text"])


def handle_question(question, df, index, mode):
    has_data = df is not None
    has_docs = index is not None

    if mode == "Data analysis":
        route = "data"
    elif mode == "Document search":
        route = "docs"
    else:
        route = route_question(question, has_data, has_docs)

    if route == "data":
        if not has_data:
            return {
                "text": "This looks like a data question, but no CSV "
                        "file is uploaded."
            }
        result = analyze_data(question, df)
        if not result["ok"]:
            return {
                "route": "data analysis",
                "code": result["code"],
                "text": "Sorry, I could not work this out. The last "
                        "error was: " + result["error"],
            }
        return {
            "route": "data analysis",
            "code": result["code"],
            "text": result["answer"] or "Here is the result.",
            "table": result["table"],
            "chart": result["chart"],
        }

    if not has_docs:
        return {
            "text": "This looks like a document question, but no PDF "
                    "is uploaded."
        }

    chunks, matrix = index
    hits = search(question, chunks, matrix)
    return {
        "route": "document search",
        "sources": hits,
        "text": answer_from_docs(question, hits),
    }


# ---------- Sidebar ----------
with st.sidebar:
    st.header("1. Upload files")
    csv_file = st.file_uploader("CSV file", type=["csv"])
    pdf_file = st.file_uploader("PDF file", type=["pdf"])
    st.header("2. Settings")
    mode = st.radio(
        "How should I answer?",
        ["Auto", "Data analysis", "Document search"],
    )
    counter_box = st.empty()
    st.caption(
        "Privacy note: on the free Gemini tier, Google may use your "
        "inputs to improve its products. Do not upload private or "
        "confidential files."
    )


# ---------- Load the files ----------
df = None
if csv_file is not None:
    try:
        df = pd.read_csv(csv_file)
    except UnicodeDecodeError:
        csv_file.seek(0)
        df = pd.read_csv(csv_file, encoding="latin-1")
    except Exception as e:
        st.sidebar.error("Could not read the CSV: " + str(e))

    if df is not None:
        st.sidebar.success(
            "CSV loaded: " + str(len(df)) + " rows, " +
            str(len(df.columns)) + " columns"
        )
        with st.expander("Preview of your data"):
            st.dataframe(df.head(20))

index = None
if pdf_file is not None:
    try:
        index = index_pdf(pdf_file.getvalue(), pdf_file.name)
        if index is None:
            st.sidebar.error(
                "No readable text found. Scanned PDFs "
                "(images) are not supported."
            )
        else:
            st.sidebar.success(
                "PDF indexed: " + str(len(index[0])) + " chunks"
            )
    except Exception as e:
        st.sidebar.error(friendly_error(e))


# ---------- Chat ----------
for message in st.session_state.messages:
    show_message(message)

question = st.chat_input("Ask a question about your data or document...")
if question:
    if st.session_state.count >= MAX_QUESTIONS:
        st.warning(
            "You reached the limit of " + str(MAX_QUESTIONS) +
            " questions for this session. Refresh the page to "
            "start again."
        )
    elif df is None and index is None:
        st.warning("Please upload a CSV or a PDF first (left sidebar).")
    else:
        st.session_state.count += 1
        user_message = {"role": "user", "text": question}
        st.session_state.messages.append(user_message)
        show_message(user_message)
        with st.spinner("Thinking..."):
            try:
                reply = handle_question(question, df, index, mode)
            except Exception as e:
                reply = {"text": friendly_error(e)}
            reply["role"] = "assistant"
            st.session_state.messages.append(reply)
            show_message(reply)

counter_box.caption(
    "Questions used: " + str(st.session_state.count) +
    " of " + str(MAX_QUESTIONS)
)