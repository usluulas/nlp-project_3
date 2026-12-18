# Position and fact retention in BookSum

For Chapter 2 of Oscar Wilde's *The Picture of Dorian Gray*, the first token
of the supporting paragraph locates each fact in one of three regions
(1–2,407, 2,408–4,813 and 4,814–7,219, counting from one).

## Manual review

Four facts per region were selected after viewing the outputs. This exploratory
sample gives minor details and major events equal weight. Each row of
fact_review.csv scores one claim only. C means correct, X contradicted,
O omitted and U unavailable to the truncated baseline. A C does not endorse
other details in the same sentence. Map scores pool all notes for a chunk size.

| Stage | Start | Middle | End | Correct out of 12 |
|---|---:|---:|---:|---:|
| Truncated baseline | 3 | 0 | 0 | 3 |
| Map 512 | 3 | 4 | 3 | 10 |
| Final 512 | 2 | 4 | 2 | 8 |
| Map 1024 | 2 | 3 | 2 | 7 |
| Final 1024 | 2 | 2 | 1 | 5 |

Only three selected facts appeared in the 1,398-token baseline input. All
three survived. Counting unavailable items measures whole-chapter coverage.
Neither final summary has a lower middle count than both edge counts.
In the 512 run, note 14 correctly identifies Dorian as stopping Basil, but
Reduce reverses their roles. In the 1024 run the bee appears in note 4 and
the theatre proposal in note 7. Both disappear during Reduce.

## Separate retrieval experiment

For each question, position_probe.py inserts the same target paragraph at
three positions among the same ordered distractors. Within each question
prompt length stays constant (1,736, 1,761 or 1,757 tokens). All prompts end
with the question. Gemma uses num_ctx 2048, seed 42, temperature 0 and a
24-token reply limit. The raw answers are in position_probe.json.

| Expected | Start | Middle | End |
|---|---|---|---|
| Schumann | Schumann | Schumann | Schumann |
| lilac | lilac | lilac-blossoms | lilac-blossoms |
| vermilion | Vermilion | Long vermilion | Long vermilion letters |

Normalized exact match scored 3/3, 1/3 and 1/3. A secondary check introduced
after inspecting the replies found the expected word in all nine answers.
These examples show variation in following the single-word instruction.
There is no clear middle-specific retrieval deficit. This small test uses a
familiar novel, and prior knowledge may help. Retrieval and summarization are
different tasks. These results cannot establish that chunking eliminates or
causally reduces position bias.

Run python position_analysis.py to aggregate reviewed labels and saved probe
responses. The script checks reviewed_texts.json to prevent reuse of labels
on changed summaries. Running python position_probe.py replaces the nine
saved responses with new local Ollama results.
