"""Run BookSum chunking, Map-Reduce, truncated baseline and ROUGE evaluation."""
import argparse
import json

from chunking import verified_chunks
from config import BOOK_ID, CHUNK_SIZES, DOCUMENT, MODEL, NUM_CTX, OUTPUT
from gemma_tokens import gemma_tokenizer


def parse_args():
    """Reject requests that would score stale summaries after a new Map run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, choices=CHUNK_SIZES)
    parser.add_argument("--map", action="store_true", help="Run local Map summarization")
    parser.add_argument("--reduce", action="store_true", help="Combine fresh or saved Map summaries")
    parser.add_argument("--baseline", action="store_true", help="Summarize the opening once, without chunking")
    parser.add_argument("--evaluate", action="store_true", help="Compare final summaries with the reference using ROUGE")
    args = parser.parse_args()
    if args.evaluate and args.map and not args.reduce:
        parser.error("Include --reduce to evaluate newly generated Map summaries.")
    return args


def run_pipeline(args, sizes):
    """Read the source only. The reference is reserved for evaluation."""
    if not DOCUMENT.exists():
        from prepare_booksum import prepare
        prepare()
    text = DOCUMENT.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Empty document")
    tokenizer = gemma_tokenizer()
    total = len(tokenizer.encode(text))
    print(f"{MODEL} | num_ctx={NUM_CTX} | document={total} tokens (no BOS)")
    print(f"BookSum | {BOOK_ID}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        from summarization import truncated_baseline
        truncated_baseline(text, tokenizer)
        if not (args.map or args.reduce):
            return
    for size in sizes:
        rows = verified_chunks(text, size, tokenizer)
        counts = [r["tokens"] for r in rows]
        path = OUTPUT / f"chunks_{size}.json"
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Limit {size}: {len(rows)} chunks {counts} | exact reconstruction OK")
        if not (args.map or args.reduce):
            continue
        from summarization import map_phase, reduce_phase
        if args.map:
            report = map_phase(rows, size, tokenizer)
        else:
            saved = OUTPUT / f"map_{size}.json"
            if not saved.exists():
                raise FileNotFoundError("Missing Map results. Run --map --reduce.")
            report = json.loads(saved.read_bytes())
        if args.reduce:
            reduce_phase(report, rows, size, tokenizer)


def main():
    args = parse_args()
    sizes = (args.chunk_size,) if args.chunk_size else CHUNK_SIZES
    if not args.evaluate or args.baseline or args.reduce:
        run_pipeline(args, sizes)
    if args.evaluate:
        from evaluation import evaluate
        evaluate(sizes)


if __name__ == "__main__":
    main()
