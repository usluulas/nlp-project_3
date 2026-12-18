"""Bootstrap this Windows project using only Python's standard library."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

from config import DOCUMENT, REFERENCE, ROOT, MODEL

PYTHON = ROOT / ".venv/Scripts/python.exe"
HOST = "http://127.0.0.1:11434"
LOCAL = build_opener(ProxyHandler({}))


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def models():
    try:
        with LOCAL.open(HOST + "/api/tags", timeout=3) as response:
            return {item["name"]: item for item in json.load(response)["models"]}
    except OSError:
        return None


def ensure_model():
    installed = models()
    if installed is None:
        print("Starting the local Ollama server...")
        subprocess.Popen(["ollama", "serve"], creationflags=subprocess.CREATE_NO_WINDOW,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        for _ in range(30):
            time.sleep(1)
            installed = models()
            if installed is not None:
                break
        else:
            raise RuntimeError("Open Ollama and retry. Cannot reach " + HOST)
    if MODEL not in installed:
        print("Downloading", MODEL, "(about 4 GB)")
        run("ollama", "pull", MODEL)
        installed = models() or {}
    model = installed.get(MODEL, {})
    if (not model.get("digest", "").removeprefix("sha256:").startswith("d01ad0579247")
            or model.get("details", {}).get("quantization_level") != "Q4_0"):
        raise RuntimeError("Expected gemma3:4b-it-qat Q4_0, model ID d01ad0579247.")


def main():
    os.environ.update(OLLAMA_HOST=HOST, PYTHONUTF8="1", BOOKSUM_LIVE="0")
    if not shutil.which("ollama"):
        raise RuntimeError("Install Ollama from https://ollama.com/download and restart VS Code.")
    print("[1/4] Preparing Python 3.14 and dependencies...")
    if not PYTHON.is_file():
        if sys.version_info[:2] == (3, 14):
            launcher = [sys.executable]
        elif shutil.which("py"):
            launcher = ["py", "-3.14"]
        else:
            raise RuntimeError("Install Python 3.14 x64 and select it in VS Code.")
        run(*launcher, "-m", "venv", ".venv")
    run(PYTHON, "-c", "import sys; sys.exit(0 if sys.version_info[:2] == (3,14) "
        "else 'Select Python 3.14 and recreate .venv.')")
    run(PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", "requirements.txt")
    run(PYTHON, "-m", "pip", "check")
    print("[2/4] Checking local Ollama and", MODEL)
    ensure_model()
    print("[3/4] Checking the BookSum chapter and reference...")
    if not all(p.is_file() for p in (DOCUMENT, REFERENCE, ROOT / "outputs/booksum/baseline_input.txt")):
        run(PYTHON, "prepare_booksum.py")
    for path, expected in (
        (DOCUMENT, "b93e1b3aad5a80ef031e021cae3f619a8f8a7a05d38a9cbabfc6ad3491d38283"),
        (REFERENCE, "a49c1a63de2deef22fc0722431d5c16e8c9d2526c522861b93779cec38d73162"),
    ):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f"Unexpected {path.name}. Run prepare_booksum.py to restore it.")
    print("[4/4] Testing the tokenizer, project code and local generation...")
    run(PYTHON, "-m", "unittest", "discover", "-q")
    run(PYTHON, "check_env.py")
    print("Setup complete. Choose Live demo, A1 or D2 in Run and Debug.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Setup failed: {error}")
