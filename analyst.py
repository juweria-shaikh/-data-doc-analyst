import io
import re

import matplotlib
matplotlib.use("Agg")  # draw charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llm import ask_llm

MAX_TRIES = 3

# Code containing any of these patterns is refused before it runs.
BLOCKED_PATTERNS = [
    r"\bimport\b", r"__", r"\bopen\s*\(", r"\bexec\s*\(", r"\beval\s*\(",
    r"\bcompile\s*\(", r"\bos\b", r"\bsys\b", r"\bsubprocess\b",
    r"\bshutil\b", r"\binput\s*\(", r"\bglobals\b", r"\blocals\b",
    r"\bgetattr\b", r"\bsetattr\b", r"\bdelattr\b", r"\bread_\w+\s*\(",
    r"\bto_(csv|excel|pickle|json|parquet|sql|html|clipboard)\s*\(",
    r"\bsavefig\b", r"\brequests\b", r"\bsocket\b", r"\bpathlib\b",
]

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "print": print, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "pow": pow, "divmod": divmod, "format": format, "repr": repr,
    "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError,
}


def clean_code(text):
    """Remove ```python fences if the model added them."""
    text = text.strip()
    text = re.sub(r"^```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def check_code(code):
    """Return a message if the code looks unsafe, otherwise None."""
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, code):
            return "Blocked for safety (matched rule: " + pattern + ")"
    return None


def run_code(code, df):
    """Run the model's code on a copy of the data and collect the outputs."""
    problem = check_code(code)
    if problem:
        return {"ok": False, "error": problem}

    plt.close("all")
    env = {
        "__builtins__": SAFE_BUILTINS,
        "pd": pd, "np": np, "plt": plt,
        "df": df.copy(),
    }

    try:
        exec(code, env)
    except Exception as e:
        plt.close("all")
        return {"ok": False, "error": type(e).__name__ + ": " + str(e)}

    chart = None
    if plt.get_fignums():
        buffer = io.BytesIO()
        plt.gcf().savefig(buffer, format="png", bbox_inches="tight", dpi=150)
        chart = buffer.getvalue()
        plt.close("all")

    table = env.get("result_table")
    if isinstance(table, pd.Series):
        table = table.to_frame()
    if not isinstance(table, pd.DataFrame):
        table = None

    answer = env.get("answer")
    return {
        "ok": True,
        "answer": None if answer is None else str(answer),
        "table": table,
        "chart": chart,
    }


def build_prompt(question, df):
    columns = "\n".join(
        "- " + str(name) + " (" + str(dtype) + ")"
        for name, dtype in df.dtypes.items()
    )
    sample = df.head(5).to_string()
    return (
        "You are an expert data analyst. A pandas DataFrame named df is "
        "already loaded.\n\n"
        "Columns:\n" + columns + "\n\n"
        "First 5 rows:\n" + sample + "\n\n"
        "Write Python code that answers the question below.\n"
        "Rules:\n"
        "- pd (pandas), np (numpy) and plt (matplotlib.pyplot) are already "
        "available. Do NOT write import statements.\n"
        "- Do not read or write any files.\n"
        "- Put a short plain-English answer (a string) in a variable "
        "named answer.\n"
        "- If a table helps, put it in a DataFrame named result_table.\n"
        "- If a chart helps, draw ONE chart with plt and give it a title "
        "and axis labels. Do not call plt.show().\n"
        "- Return ONLY the code. No explanation, no markdown fences.\n\n"
        "Question: " + question
    )


def analyze_data(question, df):
    """Ask the model for code, run it, and retry if it fails."""
    prompt = build_prompt(question, df)
    code = clean_code(ask_llm(prompt))
    result = None

    for attempt in range(MAX_TRIES):
        result = run_code(code, df)
        result["code"] = code
        if result["ok"]:
            return result
        if attempt < MAX_TRIES - 1:
            fix_prompt = (
                prompt + "\n\nYour previous code:\n" + code +
                "\n\nIt failed with this error:\n" + result["error"] +
                "\n\nReturn the corrected code only."
            )
            code = clean_code(ask_llm(fix_prompt))

    return result


def route_question(question, has_data, has_docs):
    """Decide whether a question is about the CSV data or the PDF."""
    if has_data and not has_docs:
        return "data"
    if has_docs and not has_data:
        return "docs"

    prompt = (
        "Classify the question as DATA or DOCUMENT.\n"
        "DATA = needs calculation, counting, trends or charts from an "
        "uploaded table (CSV).\n"
        "DOCUMENT = asks for information, definitions, rules or explanations "
        "from an uploaded text document (PDF).\n"
        "Question: " + question + "\n"
        "Reply with exactly one word: DATA or DOCUMENT."
    )
    reply = ask_llm(prompt).strip().upper()
    return "docs" if "DOC" in reply else "data"