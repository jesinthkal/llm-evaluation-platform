
from io import StringIO

import pytest

from src.dataset_loader import load_dataset


def test_valid_dataset():

    file = StringIO(
        "question,reference_answer,context\n"
        "What is AI?,Artificial intelligence,AI context\n"
    )

    result = load_dataset(file)

    assert len(result) == 1
    assert result.iloc[0]["question"] == "What is AI?"


def test_missing_required_column():

    file = StringIO(
        "question,context\n"
        "What is AI?,AI context\n"
    )

    with pytest.raises(ValueError):
        load_dataset(file)


def test_optional_context():

    file = StringIO(
        "question,reference_answer\n"
        "What is AI?,Artificial intelligence\n"
    )

    result = load_dataset(file)

    assert result.iloc[0]["context"] == ""


def test_empty_rows_removed():

    file = StringIO(
        "question,reference_answer\n"
        ",\n"
        "What is AI?,Artificial intelligence\n"
    )

    result = load_dataset(file)

    assert len(result) == 1


def test_empty_dataset():

    file = StringIO(
        "question,reference_answer\n"
        ",\n"
    )

    with pytest.raises(ValueError):
        load_dataset(file)


def test_duplicate_rows_removed():

    file = StringIO(
        "question,reference_answer\n"
        "What is AI?,Artificial intelligence\n"
        "What is AI?,Artificial intelligence\n"
    )

    result = load_dataset(file)

    assert len(result) == 1