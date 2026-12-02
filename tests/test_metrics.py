
import numpy as np
import pytest

from src.metrics import (
    normalize_text,
    exact_match,
    token_f1,
    cosine_similarity,
    MetricsEngine
)


def test_normalize_text():
    assert normalize_text("Hello, WORLD!") == "hello world"


def test_exact_match():
    assert exact_match("Hello World", "hello world") == 1.0


def test_exact_match_different():
    assert exact_match("Python", "Java") == 0.0


def test_exact_match_empty():
    assert exact_match("", "") == 0.0


def test_token_f1_identical():
    assert token_f1("machine learning", "machine learning") == 1.0


def test_token_f1_partial():
    assert token_f1(
        "machine learning",
        "deep learning"
    ) == pytest.approx(0.5)


def test_token_f1_no_overlap():
    assert token_f1("Python", "Java") == 0.0


def test_token_f1_empty():
    assert token_f1("", "Python") == 0.0


def test_cosine_identical():
    assert cosine_similarity(
        [1, 0],
        [1, 0]
    ) == pytest.approx(1.0)


def test_cosine_orthogonal():
    assert cosine_similarity([1, 0], [0, 1]) == 0.0


def test_cosine_zero_vector():
    assert cosine_similarity([0, 0], [1, 0]) == 0.0


class FakeEncoder:

    def encode(self, texts, normalize_embeddings=True):
        return np.array([
            [1.0, 0.0],
            [1.0, 0.0]
        ])


def test_metrics_engine():
    engine = MetricsEngine(encoder=FakeEncoder())

    result = engine.evaluate(
        "machine learning",
        "machine learning"
    )

    assert result["semantic_similarity"] == 1.0
    assert result["exact_match"] == 1.0
    assert result["token_f1"] == 1.0
