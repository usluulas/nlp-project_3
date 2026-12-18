"""Smoke-test the project environment with synthetic text and local Ollama."""

import sys
from importlib.metadata import version
from math import isclose

from ollama import Client
from rouge_score import rouge_scorer
from config import MODEL, OPTIONS


def main():
    print("Python:", sys.executable)
    for package in ("ollama", "rouge-score", "sentencepiece", "protobuf", "numpy", "matplotlib"):
        print(package, version(package))

    # Three of four words and two of three word pairs match.
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"])
    scores = scorer.score("The cat is sleeping", "The cat is running")
    for name, expected in {"rouge1": 0.75, "rouge2": 2 / 3, "rougeL": 0.75}.items():
        if not isclose(scores[name].fmeasure, expected):
            raise RuntimeError(f"Unexpected {name} score: {scores[name]}")
    print("ROUGE test passed.")

    client = Client(host="http://127.0.0.1:11434", timeout=90, trust_env=False)
    result = client.generate(
        model=MODEL,
        prompt="Summarize in one sentence: We read 12 papers. We selected 5 for review.",
        options={**OPTIONS, "num_predict": 64},
        keep_alive=0,  # Release the setup model before the measured live run.
    )
    if not result.response.strip():
        raise RuntimeError("Empty model response")
    print(result.model, result.response)


if __name__ == "__main__":
    main()
