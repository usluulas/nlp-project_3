"""BookSum chapter-level experiment settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "booksum"
DOCUMENT = DATA / "document.txt"
REFERENCE = DATA / "reference_summary.txt"
# Optional isolated run directory for live experiments. Keep the reviewed run intact.
RUN_ROOT = ROOT / "runs" / "live" if os.getenv("BOOKSUM_LIVE") == "1" else ROOT
OUTPUT = RUN_ROOT / "outputs" / "booksum"
RESULTS = RUN_ROOT / "results" / "booksum"
REVIEWS = ROOT / "reviews"
BOOK_ID = "The Picture of Dorian Gray.chapter 2"
SOURCE = "sparknotes"
MODEL = "gemma3:4b-it-qat"
NUM_CTX = 2048
CHUNK_SIZES = (512, 1024)
OPTIONS = {"num_ctx": NUM_CTX, "temperature": 0.0, "seed": 42}
MAP_OPTIONS = {**OPTIONS, "num_predict": 160, "top_k": 64, "top_p": 0.95}
REDUCE_OPTIONS = {**OPTIONS, "num_predict": 512, "top_k": 64, "top_p": 0.95}
