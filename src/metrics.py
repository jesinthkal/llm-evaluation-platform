
import os
import re
from collections import Counter

import numpy as np


def normalize_text(text):
    return " ".join(
        re.findall(r"\w+", str(text).lower())
    )


def exact_match(prediction, reference):
    prediction = normalize_text(prediction)
    reference = normalize_text(reference)

    if not reference:
        return 0.0

    return float(prediction == reference)


def token_f1(prediction, reference):
    prediction_tokens = normalize_text(prediction).split()
    reference_tokens = normalize_text(reference).split()

    if not prediction_tokens or not reference_tokens:
        return 0.0

    common = (
        Counter(prediction_tokens)
        & Counter(reference_tokens)
    )

    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)


def cosine_similarity(vector_a, vector_b):
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    score = np.dot(a, b) / denominator

    return float(np.clip(score, -1.0, 1.0))


class MetricsEngine:

    def __init__(self, encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            model_name = os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2"
            )

            encoder = SentenceTransformer(model_name)

        self.encoder = encoder

    def semantic_similarity(self, prediction, reference):
        if not prediction.strip() or not reference.strip():
            return 0.0

        embeddings = self.encoder.encode(
            [prediction, reference],
            normalize_embeddings=True
        )

        return cosine_similarity(
            embeddings[0],
            embeddings[1]
        )

    def evaluate(self, prediction, reference):
        return {
            "semantic_similarity": round(
                self.semantic_similarity(prediction, reference), 4
            ),
            "exact_match": exact_match(prediction, reference),
            "token_f1": round(
                token_f1(prediction, reference), 4
            )
        }
