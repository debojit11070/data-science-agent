import streamlit as st
import pandas as pd
from utils import get_data_sketch, apply_transformation, undo_transformation, optimize_dtypes
from agent_logic import run_expert_greeting, run_analyst_code


# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Data Agent", layout="wide", page_icon="🤖")
st.title("🤖 AI Data Science Agent v2.0")

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# ── Session State Init ────────────────────────────────────────────────────────
defaults = {
    "df": None,
    "history": [],
    "transform_log": [],
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    if "GROQ_API_KEY" in st.secrets:
        st.success("✅ Groq API Key Found")
    else:
        st.error("❌ Missing GROQ_API_KEY in secrets")

    if st.session_state.df is not None:
        usage_mb = st.session_state.df.memory_usage(deep=True).sum() / (1024 ** 2)
        st.metric("RAM Usage", f"{usage_mb:.2f} MB")
        st.metric("Shape", f"{st.session_state.df.shape[0]:,} × {st.session_state.df.shape[1]}")

    if st.session_state.transform_log:
        st.header("📋 Transformation History")
        for entry in st.session_state.transform_log:
            st.caption(f"✅ {entry}")

        if st.button("🗑️ Clear History & Reset"):
            for key in defaults:
                st.session_state[key] = defaults[key]
            st.rerun()

# ── 1. File Upload ────────────────────────────────────────────────────────────
st.header("📂 Upload Dataset")
uploaded_file = st.file_uploader("Upload a CSV file (max 10 MB)", type=["csv"])

if uploaded_file is not None:
    if uploaded_file.size > MAX_FILE_SIZE:
        st.error(
            f"❌ File too large: {uploaded_file.size / (1024**2):.2f} MB. "
            f"Please upload a file under 10 MB."
        )
        st.stop()

    # Only load if df not already in state (avoid reload on every interaction)
    if st.session_state.df is None:
        with st.spinner("Loading and optimizing dataset..."):
            raw_df = pd.read_csv(uploaded_file)
            st.session_state.df = optimize_dtypes(raw_df)
            st.session_state.transform_log.append("✅ Data loaded and dtype-optimized")
        st.rerun()

# ── All sections below only render when data is loaded ────────────────────────
if st.session_state.df is None:
    st.info("👆 Upload a CSV file to get started.")
    st.stop()

df = st.session_state.df

# ── 2. Data Preview ───────────────────────────────────────────────────────────
st.header("🔍 Data Preview")
st.dataframe(df.head(10), use_container_width=True)

# ── 3. AI Expert Insights ─────────────────────────────────────────────────────
st.markdown("---")
st.header("🧠 AI Expert Insights")

with st.spinner("Running AI analysis..."):
    sketch = get_data_sketch(df)
    report = run_expert_greeting(sketch)

# Show error badge if something went wrong with the API
if "_error" in report:
    st.warning(f"⚠️ AI analysis encountered an issue: {report['_error']}")

st.info(f"**Dataset Detected:** {report.get('dataset_guess', 'Unknown')}")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🚩 Quality Issues")
    issues = report.get("quality_issues", [])
    if issues:
        st.table(pd.DataFrame(issues))
    else:
        st.success("No major quality issues detected.")

with col2:
    st.subheader("🛠️ Recommended Fixes")
    recs = report.get("preprocessing_recommendations", [])
    if recs:
        st.dataframe(pd.DataFrame(recs), use_container_width=True)
    else:
        st.info("No preprocessing recommended.")

# Suggested analyses
analyses = report.get("suggested_analyses", [])
if analyses:
    st.subheader("💡 Suggested Analyses")
    for i, suggestion in enumerate(analyses, 1):
        st.markdown(f"**{i}.** {suggestion}")

# ── 4. Preprocessing Lab ──────────────────────────────────────────────────────
st.markdown("---")
st.header("🛠️ Preprocessing Lab")

lab_col1, lab_col2, lab_col3 = st.columns(3)

with lab_col1:
    if st.button("🗑️ Drop Missing Values", use_container_width=True):
        before_shape = st.session_state.df.shape
        apply_transformation(st.session_state.df, "Drop Missing Values")  # saves to history FIRST
        st.session_state.df = st.session_state.df.dropna()                # then transform
        after_shape = st.session_state.df.shape
        rows_dropped = before_shape[0] - after_shape[0]
        st.success(f"✅ Dropped {rows_dropped:,} rows with missing values.")
        st.rerun()

with lab_col2:
    if st.button("📋 Drop Duplicates", use_container_width=True):
        before_shape = st.session_state.df.shape
        apply_transformation(st.session_state.df, "Drop Duplicates")
        st.session_state.df = st.session_state.df.drop_duplicates()
        after_shape = st.session_state.df.shape
        rows_dropped = before_shape[0] - after_shape[0]
        st.success(f"✅ Dropped {rows_dropped:,} duplicate rows.")
        st.rerun()

with lab_col3:
    undo_disabled = len(st.session_state.history) == 0
    if st.button("↩️ Undo Last Action", disabled=undo_disabled, use_container_width=True):
        undo_transformation()

# # ── 5. Chat-to-Plot ───────────────────────────────────────────────────────────
# st.markdown("---")
# st.header("📊 Chat-to-Plot")
# st.caption("Ask for any chart using natural language. The AI writes and runs the Plotly code.")

# user_input = st.chat_input("e.g. 'Histogram of age', 'Scatter plot of income vs score'")

# if user_input:
#     with st.chat_message("user"):
#         st.write(user_input)

#     with st.chat_message("assistant"):
#         with st.spinner("Generating chart..."):
#             fig, generated_code = run_analyst_code(user_input, df)

#         if fig is not None:
#             st.plotly_chart(fig, use_container_width=True)
#             with st.expander("🔍 View Generated Code (Shadow Code)"):
#                 st.code(generated_code, language="python")
#         else:
#             st.error(f"❌ {generated_code}")
#             st.caption("Try rephrasing your request or check column names in the preview above.")

# ── 6. Download ───────────────────────────────────────────────────────────────
st.markdown("---")
st.header("⬇️ Export")

col_dl1, col_dl2 = st.columns(2)

with col_dl1:
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Cleaned Dataset (CSV)",
        data=csv_data,
        file_name="cleaned_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )

with col_dl2:
    if st.session_state.transform_log:
        log_text = "\n".join(
            [f"{i+1}. {entry}" for i, entry in enumerate(st.session_state.transform_log)]
        )
        st.download_button(
            label="📋 Download Transformation Log (TXT)",
            data=log_text.encode("utf-8"),
            file_name="transformation_log.txt",
            mime="text/plain",
            use_container_width=True,
        )