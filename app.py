import pandas as pd
import streamlit as st
from analyst import analyze_data

st.set_page_config(page_title="CSV Analyst", page_icon="📊")
st.title("📊 CSV Analyst")

csv_file = st.file_uploader("Upload a CSV file", type=["csv"])

if csv_file is not None:
    try:
        df = pd.read_csv(csv_file)
    except UnicodeDecodeError:
        csv_file.seek(0)
        df = pd.read_csv(csv_file, encoding="latin-1")

    st.write("Rows:", len(df), "| Columns:", len(df.columns))
    st.dataframe(df.head(10))

    question = st.text_input("Ask a question about your data")
    if st.button("Ask") and question:
        with st.spinner("Thinking..."):
            result = analyze_data(question, df)

        if result["ok"]:
            st.subheader("Answer")
            st.write((result["answer"] or "Here is the result.").replace("$", "\\$"))
            if result["table"] is not None:
                st.dataframe(result["table"])
            if result["chart"]:
                st.image(result["chart"])
        else:
            st.error("Could not work this out: " + result["error"])

        with st.expander("Show the Python code that was run"):
            st.code(result["code"], language="python")