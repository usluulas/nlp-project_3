"""Score saved English BookSum summaries offline, without rerunning Ollama."""
import csv
from importlib.metadata import version

from rouge_score import rouge_scorer

from config import CHUNK_SIZES, OUTPUT, REFERENCE, RESULTS

METRICS = ("rouge1", "rouge2", "rougeL")


def score_summary(reference, candidate):
    """Use the same English Porter stemming for reference and prediction."""
    if not reference.strip() or not candidate.strip():
        raise ValueError("Both reference and generated summary must contain text.")
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    return scorer.score(reference, candidate)


def evaluate(sizes=CHUNK_SIZES, *, output=OUTPUT, results=RESULTS):
    files = {"Truncated Baseline": output / "baseline_summary.txt"}
    for size in sizes:
        files[f"Map-Reduce {size}"] = output / f"final_summary_{size}.txt"
    for path in [REFERENCE, *files.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run main.py --map --reduce --baseline first.")

    reference = REFERENCE.read_text(encoding="utf-8")
    rows = []
    print("ROUGE F1 (0-1), English stemming enabled")
    print(f"{'Method':<21} {'ROUGE-1':>9} {'ROUGE-2':>9} {'ROUGE-L':>9}")
    for method, path in files.items():
        candidate = path.read_text(encoding="utf-8")
        scores = score_summary(reference, candidate)
        print(f"{method:<21}" + "".join(f"{scores[m].fmeasure:10.4f}" for m in METRICS))
        for metric in METRICS:
            score = scores[metric]
            rows.append({
                "method": method, "metric": metric, "precision": score.precision,
                "recall": score.recall, "f1": score.fmeasure,
                "reference_words": len(reference.split()), "summary_words": len(candidate.split()),
                "use_stemmer": True, "rouge_score_version": version("rouge-score"),
            })

    results.mkdir(parents=True, exist_ok=True)
    name = "rouge_scores.csv" if len(sizes) == len(CHUNK_SIZES) else f"rouge_scores_{sizes[0]}.csv"
    with (results / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {results / name}")
    return rows


if __name__ == "__main__":
    evaluate()
