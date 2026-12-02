
import json
import pytest

from src.evaluator import (
    validate_score,
    parse_judgment,
    LLMEvaluator
)


def test_valid_score():
    assert validate_score(0.8) == 0.8


def test_invalid_high_score():
    with pytest.raises(ValueError):
        validate_score(1.5)


def test_invalid_negative_score():
    with pytest.raises(ValueError):
        validate_score(-0.5)


def test_invalid_nan_score():
    with pytest.raises(ValueError):
        validate_score(float("nan"))


def test_invalid_boolean_score():
    with pytest.raises(ValueError):
        validate_score(True)


def test_parse_judgment():
    raw = json.dumps({
        "correctness": 0.9,
        "relevance": 1.0,
        "faithfulness": 0.8,
        "hallucination_risk": 0.2,
        "reasoning": "Mostly supported."
    })

    result = parse_judgment(raw, True)

    assert result["correctness"] == 0.9
    assert result["faithfulness"] == 0.8


def test_judgment_without_context():
    raw = json.dumps({
        "correctness": 1,
        "relevance": 1,
        "reasoning": "Correct answer."
    })

    result = parse_judgment(raw, False)

    assert result["faithfulness"] is None
    assert result["hallucination_risk"] is None


def test_invalid_json():
    with pytest.raises(ValueError):
        parse_judgment("invalid json", True)


class FakeMetrics:

    def evaluate(self, prediction, reference):
        return {
            "semantic_similarity": 0.9,
            "exact_match": 0.0,
            "token_f1": 0.8
        }


class FailedJudge:

    def judge(self, prompt, model):
        raise RuntimeError("API unavailable")


def test_failed_judge_preserves_metrics():

    evaluator = LLMEvaluator(
        FailedJudge(),
        FakeMetrics()
    )

    result = evaluator.evaluate(
        "Question",
        "Generated answer",
        "Reference answer",
        "Context"
    )

    assert result["semantic_similarity"] == 0.9
    assert result["correctness"] is None
    assert result["judge_status"] == "failed"
