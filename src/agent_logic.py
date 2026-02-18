import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import types
from groq import Groq

# ── Groq Client ───────────────────────────────────────────────────────────────
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# ── System Prompts ────────────────────────────────────────────────────────────

STRATEGIST_PROMPT = """
You are a senior data scientist. You will receive a dataset metadata block.
Return ONLY valid JSON with exactly these keys — no markdown, no explanation:
{
  "dataset_guess": "one sentence describing what this dataset likely represents",
  "quality_issues": [
    {"issue": "description", "column": "column_name", "severity": "high|medium|low"}
  ],
  "preprocessing_recommendations": [
    {"action": "what to do", "column": "column_name", "method": "specific technique", "reason": "why"}
  ],
  "suggested_analyses": ["analysis 1", "analysis 2", "analysis 3"]
}
Be precise. Do not reference columns that are not in the metadata.
"""

ANALYST_PROMPT = """
You are a Python data scientist. Generate ONLY executable Python code.
The dataframe is already loaded as 'df'.
Available: pandas as pd, numpy as np, plotly.express as px, plotly.graph_objects as go.

Rules:
1. Return ONLY a Python code block — no markdown fences, no explanation.
2. The FINAL LINE must assign the result to a variable called 'output' (a Plotly Figure).
3. Wrap all logic in try/except — never let the code crash silently.
4. Do not attempt to read files or access the internet.
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_safe_builtins() -> dict:
    """
    Returns a restricted builtins dict that blocks dangerous calls.
    Handles both module-type and dict-type __builtins__ safely.
    """
    raw = __builtins__
    if isinstance(raw, types.ModuleType):
        builtins_dict = vars(raw)
    elif isinstance(raw, dict):
        builtins_dict = raw
    else:
        builtins_dict = {}

    blocked = {'open', '__import__', 'eval', 'exec', 'compile',
               'breakpoint', 'input', '__loader__', '__spec__'}
    return {k: v for k, v in builtins_dict.items() if k not in blocked}


# ── Agent Functions ───────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def run_expert_greeting(metadata_block: str) -> dict:
    """
    Tier 2 — Strategist (70B).
    Cached per unique metadata block. Returns structured dict.
    Falls back to an error dict instead of raising, so cache doesn't
    permanently store a broken state.
    """
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": STRATEGIST_PROMPT},
                {"role": "user",   "content": metadata_block}
            ],
            max_tokens=1024,
            temperature=0.2
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if model added them despite instructions
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        return json.loads(raw)

    except json.JSONDecodeError as e:
        return {
            "dataset_guess": "Could not parse AI response. Try re-uploading the file.",
            "quality_issues": [],
            "preprocessing_recommendations": [],
            "suggested_analyses": [],
            "_error": str(e)
        }
    except Exception as e:
        return {
            "dataset_guess": f"API error: {str(e)}",
            "quality_issues": [],
            "preprocessing_recommendations": [],
            "suggested_analyses": [],
            "_error": str(e)
        }


def run_analyst_code(user_request: str, df: pd.DataFrame, max_retries: int = 2):
    """
    Tier 1 — Analyst (8B).
    Generates Plotly code and executes it in a restricted namespace.
    Retries up to max_retries times if execution fails, sending the
    error back to the LLM so it can self-correct.
    Returns (figure, code_string) or (None, error_string).
    """
    messages = [
        {"role": "system", "content": ANALYST_PROMPT},
        {
            "role": "user",
            "content": (
                f"DataFrame columns and dtypes:\n{df.dtypes.to_string()}\n\n"
                f"User request: {user_request}"
            )
        }
    ]

    safe_builtins = _build_safe_builtins()

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages,
                max_tokens=600,
                temperature=0.1
            )
            code = response.choices[0].message.content.strip()

            # Strip markdown fences if present
            if "```" in code:
                parts = code.split("```")
                code = parts[1] if len(parts) > 1 else parts[0]
                if code.startswith("python"):
                    code = code[6:]
            code = code.strip()

            # Execute in restricted namespace
            safe_ns = {
                "df": df.copy(),
                "px": px,
                "go": go,
                "pd": pd,
                "np": np,
                "output": None,
                "__builtins__": safe_builtins,
            }
            exec(code, safe_ns)

            fig = safe_ns.get("output")
            if fig is None:
                raise ValueError("Code executed but 'output' was not assigned.")

            return fig, code

        except Exception as e:
            error_msg = str(e)
            if attempt < max_retries:
                # Send the error back to the LLM for self-correction
                messages.append({"role": "assistant", "content": code})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your code raised this error:\n{error_msg}\n\n"
                        f"Fix it and return only the corrected Python code."
                    )
                })
            else:
                return None, f"Failed after {max_retries + 1} attempts. Last error: {error_msg}"