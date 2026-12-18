"""Validate and aggregate a manual, sentence-level review of the saved outputs."""
import csv
import json
import re
from collections import Counter

from config import DOCUMENT, OUTPUT, RESULTS, REVIEWS
from position_analysis import fingerprints

FILES = {"baseline": "baseline_summary.txt", "512": "final_summary_512.txt",
         "1024": "final_summary_1024.txt"}
LABELS = ("supported", "contradicted", "unsupported")
ORIGINS = ("baseline", "map", "reduce", "mixed")


def read(path):
    return path.read_text(encoding="utf-8")


def review():
    if fingerprints() != json.loads(read(REVIEWS / "reviewed_texts.json")):
        raise ValueError("The reviewed texts changed. Recheck manual annotations first.")
    with (REVIEWS / "hallucination_labels.psv").open(encoding="utf-8") as stream:
        labels = list(csv.DictReader(stream, delimiter="|"))
    rows = []
    for method, filename in FILES.items():
        baseline = method == "baseline"
        source = read(OUTPUT / "baseline_input.txt" if baseline else DOCUMENT).splitlines()
        notes = {}
        if not baseline:
            report = json.loads(read(OUTPUT / f"map_{method}.json"))
            notes = {str(x["id"]): x["summary"] for x in report["summaries"]}
        sentences = re.split(r"(?<=[.!?])\s+", read(OUTPUT / filename).strip())
        annotations = [x for x in labels if x["method"] == method]
        for i, (sentence, item) in enumerate(zip(sentences, annotations, strict=True), 1):
            label, origin = item["label"], item["origin"]
            allowed = {"baseline"} if baseline else {"map", "reduce", "mixed"}
            if label == "supported":
                allowed = {"-"}
            if int(item["sentence"]) != i or label not in LABELS or origin not in allowed:
                raise ValueError(f"Invalid review entry {method}/{i}")
            line_ids = list(map(int, item["lines"].split()))
            if not line_ids or any(n < 1 or not source[n-1].strip() for n in line_ids):
                raise ValueError(f"Missing evidence for {method}/{i}")
            evidence = "\n".join(f"L{n}: {source[n-1]}" for n in line_ids)
            ids = [] if baseline else item["notes"].split()
            map_text = "\n".join(f"Map {n}: {notes[n]}" for n in ids)
            rows.append(dict(**item, generated_sentence=sentence, source_evidence=evidence,
                             map_evidence=map_text))
    if len(rows) != len(labels):
        raise ValueError("Unmatched review labels")
    return rows


def aggregate(rows):
    totals = []
    for method in FILES:
        group = [r for r in rows if r["method"] == method]
        labels = Counter(r["label"] for r in group)
        origins = Counter(r["origin"] for r in group)
        totals.append({"method": method, "sentences": len(group),
                       **{key: labels[key] for key in LABELS},
                       **{f"origin_{key}": origins[key] for key in ORIGINS}})
    return totals


def main():
    rows = review()
    totals = aggregate(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, data in [("hallucination_review", rows), ("hallucination_counts", totals)]:
        with (RESULTS / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    for row in totals:
        print(row)


if __name__ == "__main__":
    main()
