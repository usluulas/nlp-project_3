"""Small controlled retrieval check, separate from the summary evaluation."""
import json
import re

from ollama import Client
from config import DOCUMENT, MODEL, NUM_CTX, OPTIONS, RESULTS
from gemma_tokens import gemma_tokenizer

QUESTIONS = [
    (1, "Who composed the music Dorian is looking at?", "schumann"),
    (75, "What type of blossoms does Dorian bury his face in?", "lilac"),
    (115, "What exact colour are the letters of the painter's signature?", "vermilion"),
]
PROMPT = """Answer the question using only these independent extracts.
Return only the single word requested. If absent, return UNKNOWN.

{context}

Question: {question}"""


def main():
    tokenizer = gemma_tokenizer()
    lines = DOCUMENT.read_text(encoding="utf-8").splitlines()
    # Keep distractors in the same order. Exclude all answer occurrences.
    filler = []
    for line in lines:
        if not line or any(answer in line.lower() for _, _, answer in QUESTIONS):
            continue
        if len(tokenizer.encode("\n\n".join(filler + [line]))) <= 1630:
            filler.append(line)
    midpoint = min(range(len(filler)), key=lambda i: abs(
        len(tokenizer.encode("\n\n".join(filler[:i]))) - 815))
    client = Client(host="http://127.0.0.1:11434", trust_env=False, timeout=180)
    options = {**OPTIONS, "num_predict": 24, "top_k": 64, "top_p": 0.95}
    rows = []
    for number, question, answer in QUESTIONS:
        target = lines[number - 1]
        if answer not in target.lower():
            raise ValueError("Source changed")
        for position, index in [("start", 0), ("middle", midpoint), ("end", len(filler))]:
            context = "\n\n".join(filler[:index] + [target] + filler[index:])
            prompt = PROMPT.format(context=context, question=question)
            if len(tokenizer.encode(prompt)) + 32 + options["num_predict"] > NUM_CTX:
                raise ValueError("Probe exceeds context window")
            result = client.generate(model=MODEL, prompt=prompt, options=options)
            if result.done_reason != "stop" or result.prompt_eval_count < len(tokenizer.encode(prompt)) - 2:
                raise ValueError("Incomplete probe")
            reply = result.response.strip()
            exact = re.sub(r"[^a-z]", "", reply.lower()) == answer
            offset = len(tokenizer.encode(context[:context.lower().index(answer)]))
            rows.append(dict(line=number, question=question, expected=answer, position=position,
                             offset=offset, prompt_tokens=result.prompt_eval_count, reply=reply, exact=exact))
            print(position, answer, offset, result.prompt_eval_count, repr(reply), exact, flush=True)
    directory = RESULTS
    directory.mkdir(parents=True, exist_ok=True)
    report = dict(model=MODEL, options=options, prompt=PROMPT, trials=rows)
    (directory / "position_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
