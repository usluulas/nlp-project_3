"""Summarize passages independently and combine their summaries with local Gemma."""
from hashlib import sha256
import json
from time import perf_counter

from ollama import Client

from config import MAP_OPTIONS, MODEL, NUM_CTX, OUTPUT, REDUCE_OPTIONS


MAP_PROMPT = """Write a concise factual plot summary of this excerpt in English.
Use two short sentences, at most 50 words. Output only the summary.
Focus on the main change in the scene and how the characters respond.
Check who performs each action against the narrator's exact wording.
Keep role labels such as "the speaker" or "the painter" when names are uncertain.
Distinguish requests, wishes and threats from actions that actually happen.
If someone intervenes, say who stops whom. If this is a speech, state its main idea.
Use only this excerpt. Do not infer motives, later events or identities.

Passage:
{text}"""


def summarize_chunk(client, row, tokenizer):
    prompt = MAP_PROMPT.format(text=row["text"])
    # Reserve space for the Ollama chat template and the entire reply.
    if len(tokenizer.encode(prompt)) + 32 + MAP_OPTIONS["num_predict"] > NUM_CTX:
        raise ValueError(f"Chunk {row['id']} exceeds the Map context budget")
    started = perf_counter()
    result = client.generate(model=MODEL, prompt=prompt, options=MAP_OPTIONS)
    elapsed = perf_counter() - started
    summary = result.response.strip()
    if not summary or not result.done or result.done_reason == "length":
        raise RuntimeError(f"Missing or incomplete Map output for chunk {row['id']}")
    if result.prompt_eval_count + MAP_OPTIONS["num_predict"] > NUM_CTX:
        raise RuntimeError("Ollama prompt exceeded the planned budget")
    return {
        "id": row["id"], "source_tokens": row["tokens"], "summary": summary,
        "summary_tokens": len(tokenizer.encode(summary)),
        "prompt_tokens": result.prompt_eval_count, "generated_tokens": result.eval_count,
        "stop_reason": result.done_reason, "seconds": round(elapsed, 3),
        "load_seconds": round((result.load_duration or 0) / 1e9, 3),
    }


def chunk_digest(rows):
    """Bind each saved Map run to the exact chunk texts and boundaries."""
    payload = json.dumps([row["text"] for row in rows], ensure_ascii=False)
    return sha256(payload.encode()).hexdigest()


def map_phase(rows, size, tokenizer, *, output=None):
    """Run independent calls in reading order and save timing and prompt settings."""
    client = Client(host="http://127.0.0.1:11434", trust_env=False, timeout=180)
    summaries = []
    start = perf_counter()
    for row in rows:
        item = summarize_chunk(client, row, tokenizer)
        summaries.append(item)
        print(f"\nMap {item['id']}/{len(rows)} | {item['source_tokens']} input tokens | "
              f"{item['seconds']} s\n{item['summary']}", flush=True)

    combined = "\n\n".join(item["summary"] for item in summaries)
    report = {
        "model": MODEL, "options": MAP_OPTIONS, "prompt_template": MAP_PROMPT,
        "chunks_sha256": chunk_digest(rows),
        "chunk_size": size, "seconds": round(perf_counter() - start, 3),
        "combined_tokens": len(tokenizer.encode(combined)), "summaries": summaries,
    }
    path = (output or OUTPUT) / f"map_{size}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Map complete: {report['combined_tokens']} tokens in {report['seconds']} s")
    return report


REDUCE_PROMPT = """Write one coherent English plot summary of the chapter using
only the chronological notes below. Aim for 200-250 words in present tense.
Preserve the important events from the beginning, middle and end, including
the characters' decisions and consequences. Merge repetitions. Treat alternate
names for the same person consistently. Do not turn a wish into an action.
If notes conflict, omit uncertain details instead of guessing. Do not add
events from the rest of the book. Output only the summary in plain paragraphs.

Notes:
{notes}"""

# Keep the same output budget and target the low end of the original range.
RETRY_PROMPT = """Summarize these chronological notes in one compact paragraph.
Write 200 words at most. Use short English sentences in the present tense.
Cover the beginning, middle and end. Preserve who does what. Use only the
notes, omit uncertain details and output only the summary.

Notes:
{notes}"""


def reduce_phase(report, rows, size, tokenizer, *, output=None):
    """Reject stale notes before combining them in a single model call."""
    if report.get("chunks_sha256") != chunk_digest(rows):
        raise ValueError("Map source changed. Run --map --reduce.")
    items = report["summaries"]
    if (report["model"] != MODEL or report["chunk_size"] != size
            or report["options"] != MAP_OPTIONS or report["prompt_template"] != MAP_PROMPT
            or not items or len(items) != len(rows)):
        raise ValueError("Incompatible Map results. Run --map --reduce.")
    for i, (item, row) in enumerate(zip(items, rows), 1):
        if (item["id"] != i or item["source_tokens"] != row["tokens"]
                or not item["summary"].strip() or item["stop_reason"] != "stop"):
            raise ValueError(f"Invalid Map result at position {i}")

    notes = "\n\n".join(item["summary"] for item in items)
    print(f"Reduce: {len(items)} summaries, {len(tokenizer.encode(notes))} input tokens before instructions")
    start = perf_counter()
    for template in (REDUCE_PROMPT, RETRY_PROMPT):
        prompt = template.format(notes=notes)
        prompt_tokens = len(tokenizer.encode(prompt))
        if prompt_tokens + 32 + REDUCE_OPTIONS["num_predict"] > NUM_CTX:
            raise ValueError("Reduce input too long. Group the summaries before reducing.")
        if template == REDUCE_PROMPT:
            client = Client(host="http://127.0.0.1:11434", trust_env=False, timeout=180)
        result = client.generate(model=MODEL, prompt=prompt, options=REDUCE_OPTIONS)
        if result.done_reason != "length":
            break
        if template == RETRY_PROMPT:
            raise RuntimeError("Both Reduce attempts reached the token limit. No partial summary saved.")
        print(f"Reduce reached {REDUCE_OPTIONS['num_predict']} tokens. "
              "Retrying once with the same notes and a 200-word maximum.", flush=True)
    seconds = round(perf_counter() - start, 3)
    summary = result.response.strip()
    if not summary or not result.done or result.done_reason != "stop":
        raise RuntimeError("Missing or incomplete Reduce output")
    if not prompt_tokens - 2 <= result.prompt_eval_count <= NUM_CTX - REDUCE_OPTIONS["num_predict"]:
        raise RuntimeError("Check Ollama prompt token count for possible truncation")

    metrics = {
        "model": MODEL, "options": REDUCE_OPTIONS, "prompt_template": template,
        "retried_after_length": template == RETRY_PROMPT,
        "chunk_size": size, "map_count": len(items),
        "notes_sha256": sha256(notes.encode()).hexdigest(),
        "notes_tokens": len(tokenizer.encode(notes)), "prompt_tokens": result.prompt_eval_count,
        "generated_tokens": result.eval_count, "stop_reason": result.done_reason,
        "seconds": seconds, "load_seconds": round((result.load_duration or 0) / 1e9, 3),
        "summary_tokens": len(tokenizer.encode(summary)), "words": len(summary.split()),
        "summary": summary,
    }
    output = output or OUTPUT
    (output / f"reduce_{size}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / f"final_summary_{size}.txt").write_text(summary, encoding="utf-8")
    print(f"Final summary ({metrics['words']} words, {seconds} s):\n{summary}\n")
    return metrics


BASELINE_PROMPT = """Write one coherent English plot summary using only the
passage below. Aim for 200-250 words in present tense. Preserve the important
events in order, including the characters' decisions and consequences.
Merge repetitions. Treat alternate names for the same person consistently.
Do not turn a wish into an action. Omit uncertain details instead of guessing.
Do not complete an unfinished sentence or add events from the rest of the book.
Output only the summary in plain paragraphs.

Passage:
{text}"""

TEMPLATE_RESERVE = 32  # same allowance for Ollama formatting as in Reduce


def baseline_prefix(text, tokenizer):
    """Keep the first tokens only, leaving room for instructions and the reply."""
    prompt_limit = NUM_CTX - REDUCE_OPTIONS["num_predict"] - TEMPLATE_RESERVE
    instructions = len(tokenizer.encode(BASELINE_PROMPT.format(text="")))
    ids = tokenizer.encode(text)
    end = min(len(ids), prompt_limit - instructions)
    while end > 0:
        prefix = tokenizer.decode(ids[:end])
        # A cut inside a multi-byte character may decode to a replacement character.
        if prefix.strip() and text.startswith(prefix):
            prompt = BASELINE_PROMPT.format(text=prefix)
            if len(tokenizer.encode(prompt)) <= prompt_limit:
                return prefix
        end -= 1
    raise ValueError("No usable opening fits the baseline context budget")


def truncated_baseline(text, tokenizer, *, output=None):
    prefix = baseline_prefix(text, tokenizer)
    prompt = BASELINE_PROMPT.format(text=prefix)
    estimated = len(tokenizer.encode(prompt))
    source_tokens = len(tokenizer.encode(prefix))
    print(f"Baseline: first {source_tokens} document tokens, one local call")
    client = Client(host="http://127.0.0.1:11434", trust_env=False, timeout=180)
    start = perf_counter()
    result = client.generate(model=MODEL, prompt=prompt, options=REDUCE_OPTIONS)
    seconds = round(perf_counter() - start, 3)
    summary = result.response.strip()
    if not summary or not result.done or result.done_reason != "stop":
        raise RuntimeError("Missing or incomplete baseline output")
    if not estimated - 2 <= result.prompt_eval_count <= NUM_CTX - REDUCE_OPTIONS["num_predict"]:
        raise RuntimeError("Unexpected baseline prompt size, check for truncation")

    report = {
        "model": MODEL, "options": REDUCE_OPTIONS, "prompt_template": BASELINE_PROMPT,
        "document_sha256": sha256(text.encode()).hexdigest(),
        "document_tokens": len(tokenizer.encode(text)), "source_tokens": source_tokens,
        "template_reserve": TEMPLATE_RESERVE, "prompt_tokens": result.prompt_eval_count,
        "generated_tokens": result.eval_count, "stop_reason": result.done_reason,
        "seconds": seconds, "load_seconds": round((result.load_duration or 0) / 1e9, 3),
        "summary_tokens": len(tokenizer.encode(summary)), "words": len(summary.split()),
        "summary": summary,
    }
    output = output or OUTPUT
    (output / "baseline_input.txt").write_bytes(prefix.encode())
    (output / "baseline_summary.txt").write_bytes(summary.encode())
    (output / "baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Baseline summary ({report['words']} words, {seconds} s):\n{summary}")
    return report
