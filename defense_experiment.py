"""Two short offline defense experiments on local data. No project files change."""
import argparse
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import chunking
from config import DOCUMENT


def missing_append():
    """Remove only the append inside the overflow branch of a temporary copy."""
    from gemma_tokens import gemma_tokenizer

    path = Path(chunking.__file__)
    code = path.read_text(encoding="utf-8")
    target = "            chunks.append(current)\n"
    if code.splitlines(keepends=True).count(target) != 1:
        raise RuntimeError("Inspect chunking.py before repeating this experiment.")
    print("A1 | Removing the overflow append on line", code.splitlines(keepends=True).index(target)+1)
    print("Removed line:", target.strip())
    text = DOCUMENT.read_text(encoding="utf-8")
    tokenizer = gemma_tokenizer()
    print(f"Full chapter: {len(tokenizer.encode(text))} tokens")
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "no_append.py"
        copy.write_text(code.replace(target, "", 1), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("no_append", copy)
        changed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(changed)
        print("Limit   Version        Chunks   Retained tokens   Exact reconstruction")
        for size in (512, 1024):
            for label, module in [("Original", chunking), ("Removed", changed)]:
                chunks = module.split_document(text, size, tokenizer)
                joined = "".join(chunks)
                print(f"{size:<8}{label:<15}{len(chunks):<9}{len(tokenizer.encode(joined)):<18}{joined == text}")
            try:
                changed.verified_chunks(text, size, tokenizer)
            except ValueError as error:
                print("Expected rejection:", error)
            else:
                raise AssertionError("Verification failed to catch missing text")
    if path.read_text(encoding="utf-8") != code:
        raise RuntimeError("Source changed during the experiment")
    print("Original chunking.py unchanged.")


def reverse_roles():
    """A controlled example, not an additional BookSum model output."""
    from evaluation import score_summary

    reference = "Dorian stops Basil."
    candidate = "Basil stops Dorian."
    print("D2 | Constructed role reversal")
    print("Reference:", reference)
    print("Candidate:", candidate)
    for metric, score in score_summary(reference, candidate).items():
        print(f"{metric} F1 = {score.fmeasure:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Omit the flag to run both experiments.")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--a1", action="store_true", help="Run only the missing append experiment")
    choice.add_argument("--d2", action="store_true", help="Run only the ROUGE role reversal experiment")
    args = parser.parse_args()
    if args.a1:
        missing_append()
    elif args.d2:
        reverse_roles()
    else:
        missing_append()
        print()
        reverse_roles()


if __name__ == "__main__":
    main()
