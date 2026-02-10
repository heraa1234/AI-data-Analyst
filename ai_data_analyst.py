import tempfile
import csv
import streamlit as st
import pandas as pd

from agno.agent import Agent
from agno.models.ollama import Ollama
from agno.tools.duckdb import DuckDbTools
from agno.tools.pandas import PandasTools


# --------------------------------------------------
# Function to preprocess and save the uploaded file
# --------------------------------------------------
def preprocess_and_save(file):
    try:
        # Read file
        if file.name.endswith(".csv"):
            df = pd.read_csv(
                file,
                encoding="utf-8",
                na_values=["NA", "N/A", "missing"]
            )
        elif file.name.endswith(".xlsx"):
            df = pd.read_excel(
                file,
                na_values=["NA", "N/A", "missing"]
            )
        else:
            st.error("Unsupported file format. Upload CSV or Excel.")
            return None, None, None

        # Clean string columns
        for col in df.select_dtypes(include=["object"]):
            df[col] = (
                df[col]
                .astype(str)
                .replace({r'"': '""'}, regex=True)
            )

        # Parse dates and numerics
        for col in df.columns:
            if "date" in col.lower():
                df[col] = pd.to_datetime(df[col], errors="coerce")
            else:
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    pass

        # Save to temp CSV
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".csv"
        ) as temp_file:
            temp_path = temp_file.name
            df.to_csv(
                temp_path,
                index=False,
                quoting=csv.QUOTE_ALL
            )

        return temp_path, df.columns.tolist(), df

    except Exception as e:
        st.error(f"Error processing file: {e}")
        return None, None, None


# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.set_page_config(page_title="Data Analyst Agent", layout="wide")
st.title("📊 Data Analyst Agent (Ollama)")

st.sidebar.success("Using local Ollama model")


# --------------------------------------------------
# File Upload
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    temp_path, columns, df = preprocess_and_save(uploaded_file)

    if temp_path and columns and df is not None:
        st.subheader("Uploaded Data")
        st.dataframe(df, use_container_width=True)

        st.write("**Columns:**", columns)

        # --------------------------------------------------
        # DuckDB Setup
        # --------------------------------------------------
        duckdb_tools = DuckDbTools()
        duckdb_tools.load_local_csv_to_table(
            path=temp_path,
            table="uploaded_data",
        )

        # --------------------------------------------------
        # Agent Initialization (OLLAMA)
        # --------------------------------------------------
        data_analyst_agent = Agent(
            model=Ollama(id="mistral"),
            tools=[duckdb_tools, PandasTools()],
            system_message="""
You are an expert data analyst.

Rules:
- The data is in a DuckDB table called `uploaded_data`
- Prefer SQL via DuckDB tools for analysis
- Use Pandas only when necessary
- Return clear explanations and results
- If useful, include aggregates, trends, or summaries
""",
            markdown=True,
        )

        # --------------------------------------------------
        # Session State
        # --------------------------------------------------
        if "generated_code" not in st.session_state:
            st.session_state.generated_code = None

        # --------------------------------------------------
        # User Query
        # --------------------------------------------------
        st.subheader("Ask a question about your data")
        user_query = st.text_area(
            "Example: What are the top 5 categories by total sales?"
        )

        st.info("💡 For detailed logs or SQL, check your terminal output")

        if st.button("Submit Query"):
            if not user_query.strip():
                st.warning("Please enter a query.")
            else:
                try:
                    with st.spinner("Processing your query..."):
                        response = data_analyst_agent.run(user_query)

                        if hasattr(response, "content"):
                            response_content = response.content
                        else:
                            response_content = str(response)

                    st.markdown(response_content)

                except Exception as e:
                    st.error(f"Agent error: {e}")
                    st.error(
                        "Try rephrasing your question or checking the data format."
                    )
