"""Aggregate manually reviewed atomic facts for one fixed BookSum output set."""
import csv
import json
import re
from hashlib import sha256

from config import DOCUMENT, OUTPUT, RESULTS, REVIEWS
from gemma_tokens import gemma_tokenizer

METHODS = ["baseline", "map_512", "final_512", "map_1024", "final_1024"]
# Manual semantic labels after reading the original and outputs.
# C = correct focal claim, X = contradicted, O = omitted, U = unavailable.
# Map columns pool all notes for that size. Additional claims are not scored.
# Source line, fact, labels in METHODS order, supporting Map ids (512 / 1024).
FACTS = [
    (1, "Dorian wants Schumann's music", "CCCCC", "1", "1"),
    (25, "Dorian asks Lord Henry to stay", "CCXCC", "3", "1"),
    (43, "Lord Henry calls all influence immoral", "COOOO", "-", "-"),
    (53, "Dorian asks for silence", "UCCOO", "5", "-"),
    (75, "Dorian encounters lilacs in the garden", "UCCOO", "7", "-"),
    (95, "Lord Henry warns Dorian his beauty will fade", "UCCCC", "8-9", "4"),
    (97, "Dorian watches a bee", "UCCCO", "10", "4"),
    (115, "Hallward signs the finished portrait", "UCCCC", "11", "5"),
    (145, "Dorian wishes the portrait would age in his place", "UCCOO", "13", "-"),
    (177, "Dorian stops Basil from destroying the painting", "UCXOO", "14", "-"),
    (199, "Lord Henry proposes a theatre outing", "UCCCO", "15", "7"),
    (271, "Basil is the one distressed after the departure", "UXXCC", "17", "8"),
]


def fingerprints():
    paths = [DOCUMENT, OUTPUT / "baseline_input.txt", OUTPUT / "baseline_summary.txt"]
    paths += [OUTPUT / f"final_summary_{n}.txt" for n in (512, 1024)]
    texts = {p.name: p.read_text(encoding="utf-8") for p in paths}
    for n in (512, 1024):
        name = f"map_{n}.json"
        report = json.loads((OUTPUT / name).read_text(encoding="utf-8"))
        texts[name] = "\n\n".join(item["summary"] for item in report["summaries"])
    return {key: sha256(value.encode()).hexdigest() for key, value in texts.items()}


def main():
    manifest = REVIEWS / "reviewed_texts.json"
    if fingerprints() != json.loads(manifest.read_text(encoding="utf-8")):
        raise ValueError("Texts changed. Review the fact labels again before using these counts.")
    text = DOCUMENT.read_text(encoding="utf-8")
    prefix = (OUTPUT / "baseline_input.txt").read_text(encoding="utf-8")
    tokenizer = gemma_tokenizer()
    total = len(tokenizer.encode(text))
    lines = text.splitlines(keepends=True)
    groups = ["start", "middle", "end"]
    rows = []
    for line, claim, labels, small, large in FACTS:
        offset = len(tokenizer.encode("".join(lines[:line-1])))
        region = groups[3 * offset // total]
        if (labels[0] == "U") != (offset >= len(tokenizer.encode(prefix))):
            raise ValueError("Check baseline visibility")
        rows.append(dict(region=region, source_line=line, first_token=offset+1, fact=claim,
                         **dict(zip(METHODS, labels, strict=True)), notes_512=small, notes_1024=large))
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "fact_review.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Correct facts / 4 per region (coverage including unavailable facts)")
    for method in METHODS:
        counts = [sum(r[method] == "C" for r in rows if r["region"] == g) for g in groups]
        print(method, counts, sum(counts))

    probe = json.loads((RESULTS / "position_probe.json").read_text(encoding="utf-8"))
    for group in groups:
        trials = [x for x in probe["trials"] if x["position"] == group]
        # Secondary, post-hoc measure: did the reply contain the expected word?
        hits = sum(x["expected"] in re.findall("[a-z]+", x["reply"].lower()) for x in trials)
        print(group, "exact:", sum(x["exact"] for x in trials), "contains:", hits, "/", len(trials))


if __name__ == "__main__":
    main()
