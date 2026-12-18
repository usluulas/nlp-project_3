"""Run the complete BookSum experiment on screen, with no cached model answers."""
import argparse
import csv
import json
from datetime import datetime
from hashlib import sha256
from time import perf_counter, sleep

from ollama import Client

from chunking import verified_chunks
from config import CHUNK_SIZES, DOCUMENT, MAP_OPTIONS, MODEL, NUM_CTX, REDUCE_OPTIONS, REFERENCE, ROOT
from evaluation import evaluate
from gemma_tokens import gemma_tokenizer
from summarization import map_phase, reduce_phase, truncated_baseline


def section(title):
    print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72, flush=True)


def cold_start(client):
    """Release only this model, so prior requests cannot affect the first call."""
    def loaded():
        return any(m.model == MODEL for m in client.ps().models)

    if loaded():
        print(f"Unloading {MODEL} before the baseline...", flush=True)
        client.generate(model=MODEL, keep_alive=0)
        for _ in range(100):
            if not loaded():
                return
            sleep(0.2)
        raise RuntimeError("Gemma is still in use. Close other Gemma sessions and retry.")


def compare_scores(scores):
    """Check full-precision live results after scoring. Never replace them."""
    path = ROOT / "results/booksum/rouge_scores.csv"
    if not path.is_file():
        return "Recorded scores unavailable"
    with path.open(encoding="utf-8", newline="") as stream:
        recorded = {(r["method"], r["metric"]): float(r["f1"]) for r in csv.DictReader(stream)}
    live = {(r["method"], r["metric"]): r["f1"] for r in scores}
    if len(live) == 9 and live == recorded:
        return "All 9 live F1 scores match the recorded run"
    return "Live scores differ from the recorded run"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause", action="store_true", help="Wait for Enter between live stages")
    args = parser.parse_args()

    def checkpoint():
        if args.pause:
            input("\nPress Enter to continue the live run ... ")

    start = perf_counter()
    section("1 / 5    BookSum  |  The Picture of Dorian Gray, Chapter 2")
    if not DOCUMENT.is_file() or not REFERENCE.is_file():
        parser.error("Run prepare_booksum.py first.")
    text = DOCUMENT.read_text(encoding="utf-8")
    tokenizer = gemma_tokenizer()
    total = len(tokenizer.encode(text))
    print(f"Full chapter: {total:,} tokens (no BOS)   |   num_ctx: {NUM_CTX:,}   |   {total/NUM_CTX:.2f}x")
    client = Client(host="http://127.0.0.1:11434", trust_env=False, timeout=15)
    model = next((m for m in client.list().models if m.model == MODEL), None)
    if not model:
        parser.error(f"Install the local model first: ollama pull {MODEL}")
    digest = model.digest.removeprefix("sha256:")
    print(f"Local Ollama: {MODEL}   |   {model.details.quantization_level}   |   {digest[:12]}")
    if not digest.startswith("d01ad0579247") or model.details.quantization_level != "Q4_0":
        parser.error("The model differs from the reviewed experiment. Check the tag and digest.")
    print(f"Map: {MAP_OPTIONS}\nReduce and baseline: {REDUCE_OPTIONS}")
    print("Both runs use the full chapter. The human summary is reserved for ROUGE.")
    folder = ROOT / "runs" / "demo" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    checkpoint()

    section("2 / 5    Truncated baseline  |  One model call")
    cold_start(client)
    baseline = truncated_baseline(text, tokenizer, output=folder)
    print(f"Source coverage: {baseline['source_tokens'] / total:.1%}")
    checkpoint()

    times = {}
    for step, size in enumerate(CHUNK_SIZES, 3):
        section(f"{step} / 5    Map-Reduce  |  {size} tokens per chunk at most")
        rows = verified_chunks(text, size, tokenizer)
        if len(rows) < 3:
            raise ValueError("The live demonstration requires at least three chunks.")
        print(f"{len(rows)} chunks | exact reconstruction verified | zero overlap")
        print("Tokens:", [row["tokens"] for row in rows])
        (folder / f"chunks_{size}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        mapped = map_phase(rows, size, tokenizer, output=folder)
        checkpoint()
        reduced = reduce_phase(mapped, rows, size, tokenizer, output=folder)
        times[size] = round(mapped["seconds"] + reduced["seconds"], 3)
        checkpoint()

    section("5 / 5    Live results  |  Same chapter and human reference")
    scores = evaluate(output=folder, results=folder)
    comparison = compare_scores(scores)
    print(comparison)
    print("\nMeasured stage times (seconds, excluding pauses)")
    print(f"Baseline: {baseline['seconds']:.3f}   |   MR 512: {times[512]:.3f}   |   MR 1024: {times[1024]:.3f}")
    print("F1 change from 512 to 1024 tokens:")
    for metric in ("rouge1", "rouge2", "rougeL"):
        vals = {r["method"]: r["f1"] for r in scores if r["metric"] == metric}
        print(f"  {metric:<8} {vals['Map-Reduce 1024'] - vals['Map-Reduce 512']:+.4f}")
    elapsed = round(perf_counter() - start, 3)
    log = dict(model=MODEL, digest=digest, quantization=model.details.quantization_level,
               cold_start=True, score_comparison=comparison,
               document_tokens=total, document_sha256=sha256(text.encode()).hexdigest(),
               reference_sha256=sha256(REFERENCE.read_bytes()).hexdigest(),
               baseline_seconds=baseline["seconds"], map_reduce_seconds=times,
               pauses_enabled=args.pause, elapsed_seconds=elapsed)
    (folder / "run.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nComplete in {elapsed:.1f} s including pauses. Files: {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
