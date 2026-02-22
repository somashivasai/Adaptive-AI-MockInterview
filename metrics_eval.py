import json
from typing import Dict
from statistics import mean
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


# -----------------------------
# Cosine similarity helper
# -----------------------------

def cosine_similarity(text_a: str, text_b: str, max_words: int = 700) -> float:
    if not text_a or not text_b:
        return 0.0

    # Truncate long reference text to reduce length bias
    def truncate(text: str) -> str:
        words = text.split()
        return " ".join(words[:max_words])

    text_a = truncate(text_a)
    text_b = truncate(text_b)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    tfidf = vectorizer.fit_transform([text_a, text_b])

    vec_a = tfidf[0].toarray()[0]
    vec_b = tfidf[1].toarray()[0]

    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / denom)

# -----------------------------
# INTERVIEWER COSINE
# -----------------------------

def interviewer_cosine(case: Dict) -> float:
    question = case["interviewer"]["question"]

    reference = (
        case["job_description"]["full_text"] + " " +
        case["resume"]["full_text"] + " " +
        f"Difficulty level: {case['difficulty']}"
    )

    return cosine_similarity(question, reference)


# -----------------------------
# EVALUATOR COSINE
# -----------------------------
def evaluator_cosine(case: Dict) -> float:
    answer = case["candidate"]["answer"]

    reference = (
        case["interviewer"]["question"] + " " +
        case["job_description"]["full_text"] + " " +
        case["resume"]["full_text"]
    )

    return cosine_similarity(answer, reference)


# -----------------------------
# COACH COSINE
# -----------------------------

def coach_cosine(case: Dict) -> float:
    coach_feedback = " ".join(
        case["coach"]["human_feedback"]["what_to_improve"]
    )

    reference = (
        case["candidate"]["answer"] + " " +
        case["job_description"]["full_text"] + " " +
        case["resume"]["full_text"]
    )

    return cosine_similarity(coach_feedback, reference)


# -----------------------------
# DATASET-LEVEL AGGREGATION
# -----------------------------

def evaluate_dataset(path: str) -> Dict:
    with open(path, "r") as f:
        data = json.load(f)

    interviewer_scores = []
    evaluator_scores = []
    coach_scores = []

    for case in data["cases"]:
        interviewer_scores.append(interviewer_cosine(case))
        evaluator_scores.append(evaluator_cosine(case))
        coach_scores.append(coach_cosine(case))

    return {
        "interviewer_avg_cosine": mean(interviewer_scores),
        "evaluator_avg_cosine": mean(evaluator_scores),
        "coach_avg_cosine": mean(coach_scores),
        "num_cases": len(data["cases"])
    }


if __name__ == "__main__":
    results = evaluate_dataset("evaluation_dataset.json")
    print(json.dumps(results, indent=2))