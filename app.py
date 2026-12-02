
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.llm_client import LLMClient
from src.metrics import MetricsEngine
from src.evaluator import LLMEvaluator
from src.dataset_loader import load_dataset
from src.benchmark import BenchmarkEngine
from src.report_generator import summarize_results, export_csv


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="LLM Evaluation Studio",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
}
[data-testid="stMetric"] {
    background-color: #151E30;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #818CF8;
}
.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_metrics_engine():
    return MetricsEngine()


def format_metric(value, suffix=""):
    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}{suffix}"


def mean_metric(frame, column):
    if column not in frame.columns:
        return float("nan")

    return pd.to_numeric(
        frame[column],
        errors="coerce"
    ).mean()


if "results" not in st.session_state:
    st.session_state.results = None


st.title("📊 LLM Evaluation Studio")

st.caption(
    "Large Language Model Evaluation "
    "& Quality Monitoring Platform"
)

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("⚙️ Evaluation Settings")

    available_models = list(dict.fromkeys([
        os.getenv(
            "GROQ_MODEL_PRIMARY",
            "openai/gpt-oss-120b"
        ),
        os.getenv(
            "GROQ_MODEL_SECONDARY",
            "openai/gpt-oss-20b"
        )
    ]))

    selected_models = st.multiselect(
        "Select models",
        options=available_models,
        default=available_models
    )

    judge_model = st.text_input(
        "Judge model",
        value=os.getenv(
            "GROQ_JUDGE_MODEL",
            "openai/gpt-oss-120b"
        )
    )

    dataset_mode = st.radio(
        "Dataset source",
        ["Sample dataset", "Upload CSV"]
    )

    uploaded_file = None

    if dataset_mode == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload evaluation dataset",
            type=["csv"]
        )

    max_questions = st.slider(
        "Maximum questions",
        min_value=1,
        max_value=50,
        value=3
    )

    st.caption(
        "Required CSV columns: question, "
        "reference_answer. Context is optional."
    )

    run_button = st.button(
        "🚀 Run Evaluation",
        type="primary",
        use_container_width=True
    )

    if st.button(
        "Clear Results",
        use_container_width=True
    ):
        st.session_state.results = None
        st.rerun()

    st.divider()

    st.caption(
        "Questions, answers and context are sent "
        "to the Groq API. Do not upload confidential data."
    )

    st.caption(
        "Python · Groq · Sentence Transformers "
        "· Pandas · Plotly"
    )


# ---------------- DATASET ----------------

dataset = None

try:
    if dataset_mode == "Sample dataset":
        dataset = load_dataset(
            BASE_DIR / "data" / "sample_dataset.csv"
        )

    elif uploaded_file is not None:
        dataset = load_dataset(uploaded_file)

except Exception as error:
    st.error(f"Dataset error: {error}")


if dataset is not None:

    st.subheader("Evaluation Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Available Questions",
        len(dataset)
    )

    col2.metric(
        "Selected Models",
        len(selected_models)
    )

    planned = (
        min(len(dataset), max_questions)
        * len(selected_models)
    )

    col3.metric(
        "Planned Responses",
        planned
    )

    with st.expander("Preview dataset"):
        st.dataframe(
            dataset,
            use_container_width=True,
            hide_index=True
        )


# ---------------- BENCHMARK ----------------

if run_button:

    if dataset is None:
        st.warning("Select a valid dataset.")

    elif not selected_models:
        st.warning("Select at least one model.")

    elif not judge_model.strip():
        st.warning("Enter a judge model.")

    else:
        progress = st.progress(0)
        status_text = st.empty()

        def update_progress(value, message):
            progress.progress(value)
            status_text.text(message)

        try:
            with st.spinner("Initializing evaluation engine..."):

                llm_client = LLMClient()

                metrics_engine = get_metrics_engine()

                evaluator = LLMEvaluator(
                    llm_client,
                    metrics_engine,
                    judge_model
                )

                benchmark = BenchmarkEngine(
                    llm_client,
                    evaluator
                )

            results = benchmark.run(
                dataset.head(max_questions),
                selected_models,
                update_progress
            )

            st.session_state.results = results

            progress.progress(1.0)

            successful_count = (
                results["status"] == "success"
            ).sum()

            status_text.text("Benchmark finished.")

            if successful_count == len(results):
                st.success("Evaluation completed.")

            else:
                st.warning(
                    f"{successful_count}/{len(results)} "
                    "responses evaluated successfully."
                )

        except Exception as error:
            st.error(f"Evaluation error: {error}")


# ---------------- RESULTS ----------------

results = st.session_state.results

if results is not None and not results.empty:

    st.divider()
    st.header("📈 Evaluation Results")

    successful = results[
        results["status"] == "success"
    ]

    failed = results[
        results["status"] == "failed"
    ]

    if not failed.empty:
        with st.expander("Failed evaluations"):
            st.dataframe(
                failed[["model", "question", "error"]],
                use_container_width=True
            )

    if not successful.empty:

        if "judge_status" in successful.columns:
            judge_failures = successful[
                successful["judge_status"] == "failed"
            ]

            if not judge_failures.empty:
                st.warning(
                    f"{len(judge_failures)} judge requests "
                    "failed. Missing scores are excluded "
                    "from averages."
                )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Semantic Similarity",
            format_metric(
                mean_metric(
                    successful,
                    "semantic_similarity"
                )
            )
        )

        c2.metric(
            "Correctness",
            format_metric(
                mean_metric(successful, "correctness")
            )
        )

        c3.metric(
            "Faithfulness",
            format_metric(
                mean_metric(successful, "faithfulness")
            )
        )

        c4.metric(
            "Average Latency",
            format_metric(
                mean_metric(successful, "latency"),
                " s"
            )
        )

        c5, c6, c7, c8 = st.columns(4)

        c5.metric(
            "Hallucination Risk",
            format_metric(
                mean_metric(
                    successful,
                    "hallucination_risk"
                )
            )
        )

        c6.metric(
            "Token F1",
            format_metric(
                mean_metric(successful, "token_f1")
            )
        )

        c7.metric(
            "Successful Evaluations",
            f"{len(successful)}/{len(results)}"
        )

        token_total = pd.to_numeric(
            successful.get(
                "total_tokens",
                pd.Series(dtype=float)
            ),
            errors="coerce"
        ).sum(min_count=1)

        c8.metric(
            "Generation Tokens",
            "N/A" if pd.isna(token_total)
            else f"{int(token_total):,}"
        )

        summary = summarize_results(results)

        tab1, tab2, tab3, tab4 = st.tabs([
            "Model Comparison",
            "Performance",
            "Detailed Results",
            "Export Reports"
        ])

        # -------- MODEL COMPARISON --------

        with tab1:

            st.subheader("Model Quality Comparison")

            quality_columns = [
                column for column in [
                    "semantic_similarity",
                    "correctness",
                    "relevance",
                    "faithfulness",
                    "token_f1"
                ]
                if column in summary.columns
            ]

            if quality_columns:

                chart_data = summary.melt(
                    id_vars="model",
                    value_vars=quality_columns,
                    var_name="metric",
                    value_name="score"
                ).dropna(subset=["score"])

                fig = px.bar(
                    chart_data,
                    x="metric",
                    y="score",
                    color="model",
                    barmode="group",
                    template="plotly_dark",
                    title="Average Quality Scores"
                )

                fig.update_layout(
                    yaxis_range=[-1, 1.05],
                    legend_title_text="Model"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            if "hallucination_risk" in summary.columns:

                fig = px.bar(
                    summary.dropna(
                        subset=["hallucination_risk"]
                    ),
                    x="model",
                    y="hallucination_risk",
                    color="model",
                    template="plotly_dark",
                    title="Estimated Hallucination Risk"
                )

                fig.update_layout(
                    yaxis_range=[0, 1]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Model Summary")

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

        # -------- PERFORMANCE --------

        with tab2:

            st.subheader("Response Performance")

            left, right = st.columns(2)

            with left:

                fig = px.bar(
                    summary,
                    x="model",
                    y="latency",
                    color="model",
                    template="plotly_dark",
                    title="Average Response Latency"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                fig = px.bar(
                    summary,
                    x="model",
                    y="total_tokens",
                    color="model",
                    template="plotly_dark",
                    title="Average Generation Tokens"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            fig = px.scatter(
                successful,
                x="latency",
                y="semantic_similarity",
                color="model",
                hover_data=["question"],
                template="plotly_dark",
                title="Quality vs Response Latency"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # -------- DETAILED RESULTS --------

        with tab3:

            st.subheader("Individual Evaluations")

            filter_model = st.selectbox(
                "Filter model",
                ["All"] + successful[
                    "model"
                ].unique().tolist()
            )

            filtered = successful

            if filter_model != "All":
                filtered = successful[
                    successful["model"] == filter_model
                ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

            for _, row in filtered.iterrows():

                with st.expander(
                    f"{row['question']} | {row['model']}"
                ):

                    st.markdown("**Generated Answer**")
                    st.write(row["answer"])

                    st.markdown("**Reference Answer**")
                    st.write(row["reference_answer"])

                    st.markdown("**Context**")
                    st.write(row.get("context", ""))

                    st.markdown("**Judge Explanation**")
                    st.write(row.get("reasoning", ""))

                    st.markdown("**Semantic Similarity**")
                    st.write(row["semantic_similarity"])

                    st.markdown("**Response Latency**")
                    st.write(f"{row['latency']} seconds")

        # -------- EXPORT --------

        with tab4:

            st.subheader("Download Evaluation Reports")

            st.download_button(
                "Download Detailed Report",
                data=export_csv(results),
                file_name="llm_evaluation_report.csv",
                mime="text/csv"
            )

            st.download_button(
                "Download Model Summary",
                data=export_csv(summary),
                file_name="model_comparison_summary.csv",
                mime="text/csv"
            )

    else:
        st.error("No successful evaluations were recorded.")

        st.download_button(
            "Download Error Report",
            data=export_csv(results),
            file_name="evaluation_errors.csv",
            mime="text/csv"
        )

else:
    st.info(
        "Select models and a dataset, then click "
        "Run Evaluation to begin."
    )


st.divider()

st.caption(
    "Semantic similarity and LLM judge scores are "
    "quality estimates, not independently verified accuracy. "
    "Latency and token metrics cover answer generation, "
    "not judge requests."
)

st.caption(
    "LLM Evaluation Studio | AI Quality Engineering "
    "& Generative AI Monitoring"
)
