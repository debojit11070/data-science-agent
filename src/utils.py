
import pandas as pd
import numpy as np
import streamlit as st


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcasts numeric columns to smaller types to save memory.
    float64 -> float32, int64 -> smallest int that fits.
    """
    floats = df.select_dtypes(include=['float64']).columns
    df[floats] = df[floats].apply(pd.to_numeric, downcast='float')

    ints = df.select_dtypes(include=['int64']).columns
    df[ints] = df[ints].apply(pd.to_numeric, downcast='integer')

    return df


def get_data_sketch(df: pd.DataFrame) -> str:
    """
    Builds a compact metadata block (<500 tokens) for the LLM.
    Never sends raw rows — only statistics.
    Returns a safe fallback string on any error.
    """
    try:
        if df is None or df.empty:
            return "Dataset is empty or not loaded."

        block = []
        usage_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
        block.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        block.append(f"Memory Usage: {usage_mb:.2f} MB")

        # Numeric summary + skew warning
        num_cols = df.select_dtypes(include='number')
        if not num_cols.empty:
            block.append("\n--- NUMERIC SUMMARY ---")
            block.append(num_cols.describe().round(2).to_string())
            skew = num_cols.skew().round(2)
            high_skew = skew[abs(skew) > 1]
            if not high_skew.empty:
                block.append(f"HIGH SKEW WARNING: {high_skew.to_dict()}")

        # Missing values
        nulls = df.isna().sum()
        if nulls.sum() > 0:
            block.append("\n--- MISSING VALUES ---")
            for col in nulls[nulls > 0].index:
                pct = round(nulls[col] / len(df) * 100, 1)
                block.append(f"  {col}: {nulls[col]} missing ({pct}%)")

        # Categorical cardinality
        cat_cols = df.select_dtypes(include=['object', 'category'])
        if not cat_cols.empty:
            block.append("\n--- CATEGORICAL CARDINALITY ---")
            for col in cat_cols.columns:
                n = df[col].nunique()
                flag = " [HIGH CARDINALITY ⚠️]" if n > 50 else ""
                block.append(f"  {col}: {n} unique values{flag}")

        # Top correlations
        if len(num_cols.columns) > 1:
            block.append("\n--- TOP CORRELATIONS ---")
            corr = num_cols.corr().abs()
            mask = ~np.eye(len(corr), dtype=bool)
            pairs = (corr.where(mask).stack()
                        .sort_values(ascending=False).head(5))
            for (c1, c2), val in pairs.items():
                block.append(f"  {c1} <-> {c2}: {val:.2f}")

        result = "\n".join(block)
        return result if result.strip() else "Metadata extraction yielded no results."

    except Exception as e:
        return f"Error generating metadata: {str(e)}"


def apply_transformation(df: pd.DataFrame, action_name: str) -> pd.DataFrame:
    """
    Saves the current df to history BEFORE a transformation.
    Returns the original df unchanged — caller applies the actual transform.
    History is capped at 5 states to control memory.
    """
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append(df.copy())

    if len(st.session_state.history) > 5:
        st.session_state.history.pop(0)

    if "transform_log" not in st.session_state:
        st.session_state.transform_log = []

    st.session_state.transform_log.append(action_name)
    return df


def undo_transformation() -> None:
    """
    Reverts df to the previous state. Removes last log entry.
    Calls st.rerun() to refresh the UI.
    """
    if st.session_state.get("history"):
        st.session_state.df = st.session_state.history.pop()
        if st.session_state.transform_log:
            st.session_state.transform_log.pop()
        st.rerun()