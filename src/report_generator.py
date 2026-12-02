
import pandas as pd


METRIC_COLUMNS = [
    "semantic_similarity",
    "exact_match",
    "token_f1",
    "correctness",
    "relevance",
    "faithfulness",
    "hallucination_risk",
    "latency",
    "total_tokens"
]


def summarize_results(results):
    if results.empty:
        return pd.DataFrame()

    successful = results[
        results["status"] == "success"
    ].copy()

    if successful.empty:
        return pd.DataFrame()

    available_metrics = [
        column for column in METRIC_COLUMNS
        if column in successful.columns
    ]

    for column in available_metrics:
        successful[column] = pd.to_numeric(
            successful[column],
            errors="coerce"
        )

    summary = (
        successful.groupby("model")[available_metrics]
        .mean()
        .reset_index()
    )

    counts = (
        results.groupby("model")
        .size()
        .rename("attempted")
    )

    success_counts = (
        successful.groupby("model")
        .size()
        .rename("successful")
    )

    summary = summary.merge(
        counts,
        on="model"
    ).merge(
        success_counts,
        on="model"
    )

    summary["success_rate"] = (
        summary["successful"] / summary["attempted"]
    )

    return summary.round(4)


def export_csv(dataframe):
    safe = dataframe.copy()

    for column in safe.select_dtypes(
        include=["object", "string"]
    ).columns:

        safe[column] = safe[column].map(
            lambda value: "'" + value
            if isinstance(value, str)
            and value.lstrip().startswith(
                ("=", "+", "-", "@")
            )
            else value
        )

    return safe.to_csv(index=False).encode("utf-8-sig")
