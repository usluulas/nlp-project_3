# BookSum experiment results

The Picture of Dorian Gray, Chapter 2 · gemma3:4b-it-qat · num_ctx 2048

## ROUGE F1 with English stemming

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Words |
|---|---:|---:|---:|---:|
| Truncated Baseline | 0.4318 | 0.0945 | 0.1916 | 291 |
| Map-Reduce 512 | 0.4480 | 0.1175 | 0.2079 | 362 |
| Map-Reduce 1024 | 0.4293 | 0.1035 | 0.2363 | 287 |

## Runtime in seconds

| Method | Input tokens | Calls | Map | Reduce | Total |
|---|---:|---:|---:|---:|---:|
| Truncated Baseline | 1398 | 1 | — | — | 3.425 |
| Map-Reduce 512 | 7219 | 18 | 8.762 | 3.925 | 12.687 |
| Map-Reduce 1024 | 7219 | 9 | 6.725 | 3.051 | 9.776 |

## Selected facts preserved

| Method | Start / 4 | Middle / 4 | End / 4 | Total / 12 |
|---|---:|---:|---:|---:|
| Truncated Baseline | 3 | 0 | 0 | 3 |
| Map-Reduce 512 | 2 | 4 | 2 | 8 |
| Map-Reduce 1024 | 2 | 2 | 1 | 5 |

## Manual sentence review

| Method | Sentences | Supported | Contradicted | Unsupported |
|---|---:|---:|---:|---:|
| Truncated Baseline | 15 | 8 | 4 | 3 |
| Map-Reduce 512 | 19 | 5 | 12 | 2 |
| Map-Reduce 1024 | 14 | 6 | 4 | 4 |

Times are single observations. Map and Reduce were timed separately and summed.
The baseline uses one call. Input tokens count source text before instructions.
The baseline could see three start facts and no middle or end facts.
The twelve facts were selected after inspecting outputs. Coverage does not isolate position bias.
A sentence may preserve a selected fact and contradict another detail.
Counts apply only to this chapter. See position_findings.md and hallucination_findings.md.
