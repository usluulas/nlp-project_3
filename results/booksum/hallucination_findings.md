# Factual consistency of chapter summaries

I reviewed 48 generated sentences against the text available to each method.
For the baseline this was the 1,398-token prefix. For Map-Reduce it was
the full chapter. I traced questionable statements through the saved Map
notes. The human abstract was used for ROUGE only.

| Method | Sentences | Supported | Contradicted | Unsupported |
|---|---:|---:|---:|---:|
| Truncated baseline | 15 | 8 | 4 | 3 |
| Map-Reduce 512 | 19 | 5 | 12 | 2 |
| Map-Reduce 1024 | 14 | 6 | 4 | 4 |

Each sentence receives one manual label. An explicit conflict in any material
detail takes precedence. Otherwise an unverified motive, cause or interpretation
counts as unsupported. Unsupported details may be plausible. Omitted events
are tracked separately in fact_review.csv. Supported means the substantive
claims match the text. These are sentence counts, not independent error counts.
Longer sentences can contain more claims. Only one chapter was reviewed.

## Where the problems appeared

| Chunk size | Already in Map | New in Reduce | Both stages |
|---|---:|---:|---:|
| 512 | 8 | 3 | 3 |
| 1024 | 4 | 3 | 1 |

The stage labels describe the earliest visible wording and later changes.
They cannot establish the model's internal reasoning.

* Baseline sentence 9 assigns the Orleans meeting to Dorian. Lord Henry
  mentions his own appointment in lines 31 and 37 of the prefix.
* In the 512 run, Map 14 wrongly attributes a demand for destruction to
  Dorian but says that he stops Hallward. Final sentence 16 reverses the
  intervention. Lines 173–177 show Basil threatening the portrait and
  Dorian taking the knife away. This is a mixed case.
* In the 1024 run, Map 3 attributes the request for iced drinks to Hallward.
  Final sentence 5 repeats that attribution. Henry makes the request on line 71.
* Map 5 in the 1024 run places Dorian and Henry outside the studio.
  Final sentence 9 substitutes Basil for Dorian in the shared smile.
  Lines 99–105 show the painter calling the other two men inside.

The 512 run preserves eight selected facts but has twelve sentences containing
contradictions. A sentence can preserve a fact and still add a false detail.
For example, sentence 12 mentions both the bee and the signing while wrongly
making them simultaneous. These events occur in different scenes.

Run python hallucination_analysis.py to regenerate the two CSV tables from
manual annotations. If any reviewed text changes, reassess the annotations
before updating the review manifest.
