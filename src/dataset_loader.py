
import pandas as pd


REQUIRED_COLUMNS = [
    "question",
    "reference_answer"
]


def load_dataset(file):
    dataframe = pd.read_csv(
        file,
        dtype=str,
        keep_default_na=False
    )

    dataframe.columns = (
        dataframe.columns.str.strip().str.lower()
    )

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(missing)}"
        )

    if "context" not in dataframe.columns:
        dataframe["context"] = ""

    dataframe = dataframe[
        ["question", "reference_answer", "context"]
    ].copy()

    for column in dataframe.columns:
        dataframe[column] = dataframe[column].str.strip()

    dataframe = dataframe[
        (dataframe["question"] != "")
        & (dataframe["reference_answer"] != "")
    ]

    dataframe = dataframe.drop_duplicates()

    if dataframe.empty:
        raise ValueError("Dataset contains no valid questions.")

    return dataframe.reset_index(drop=True)
