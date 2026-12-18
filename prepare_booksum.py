"""Extract a single chapter and its matching human reference from BookSum."""
import csv
import hashlib
import json
import re
from urllib.request import urlretrieve

from config import BOOK_ID, DATA, DOCUMENT, OUTPUT, REFERENCE, SOURCE

URL = "https://huggingface.co/datasets/kmfoda/booksum/resolve/main/test.csv"
SHA256 = "814a6e045d56c8c2f7b539060d809589eba2075a01e0c3c74d94c669089d6728"


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA.parent / "booksum_test.csv"
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected BookSum test.csv checksum. Verify the dataset version.")

    csv.field_size_limit(5_000_000)
    with path.open(encoding="utf-8", newline="") as stream:
        matches = [row for row in csv.DictReader(stream)
                   if row["book_id"] == BOOK_ID and row["source"] == SOURCE
                   and row["is_aggregate"] == "False"]
    if len(matches) != 1:
        raise ValueError("Expected one matching chapter and summary.")
    row = matches[0]
    # Undo hard line wrapping inside paragraphs, keeping dialogue breaks.
    paragraphs = re.split(r"\n\s*\n", row["chapter"].strip())
    chapter = "\n\n".join(" ".join(p.split()) for p in paragraphs)
    reference = row["summary_text"].strip()
    if not chapter or not reference or reference in chapter:
        raise ValueError("Invalid chapter or reference.")
    DOCUMENT.write_bytes(chapter.encode("utf-8"))
    REFERENCE.write_bytes(reference.encode("utf-8"))
    # Reconstruct the reviewed prefix when distributing only generated summaries.
    baseline = OUTPUT / "baseline.json"
    if baseline.exists() and not (OUTPUT / "baseline_input.txt").exists():
        from gemma_tokens import gemma_tokenizer
        from summarization import baseline_prefix
        report = json.loads(baseline.read_bytes())
        if report["document_sha256"] == hashlib.sha256(chapter.encode()).hexdigest():
            prefix = baseline_prefix(chapter, gemma_tokenizer())
            (OUTPUT / "baseline_input.txt").write_bytes(prefix.encode())
    metadata = {k: row[k] for k in ("book_id", "bid", "chapter_path", "source", "summary_url")}
    metadata.update(dataset=URL, split="test", sha256=SHA256)
    (DATA / "source.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(BOOK_ID, len(paragraphs), "paragraphs,", len(chapter.split()), "words")
    print(SOURCE, len(reference.split()), "reference words")


if __name__ == "__main__":
    prepare()
