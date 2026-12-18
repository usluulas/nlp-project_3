"""Use VS Code's Run Python File button to select a project run by number."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def select_number(prompt, count):
    while True:
        answer = input(prompt).strip()
        if answer.lower() in {"q", "quit", "0"}:
            return None
        if answer.isdecimal() and 1 <= int(answer) <= count:
            return int(answer) - 1
        print(f"Choose 1 to {count}, or Q to exit.")


def main():
    launch = json.loads((ROOT / ".vscode/launch.json").read_text(encoding="utf-8"))
    entries = launch["configurations"]
    print("BookSum | Select a run")
    for i, entry in enumerate(entries, 1):
        print(f"  {i}. {entry['name']}")
    index = select_number("\nRun number (Q to exit): ", len(entries))
    if index is None:
        return
    entry = entries[index]
    target = [entry["program"].replace("${workspaceFolder}", str(ROOT))]
    args = entry["args"]
    print(f"\nRunning {entry['name']}\n", flush=True)
    python = PYTHON if "python" in entry else Path(sys.executable)
    if not python.is_file():
        raise SystemExit("Run 00 | Project Setup first.")
    result = subprocess.run([str(python), *target, *args], cwd=ROOT,
                            env={**os.environ, **entry["env"]})
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
