# Local long-document summarization with Gemma 3

**NLP Project III** · Oscar Wilde, *The Picture of Dorian Gray*, Chapter 2

How much of a chapter survives when its 7,219 tokens must pass through a
2,048-token context window? This Python project compares a single truncated
opening with two paragraph-aware Map-Reduce runs. All generation uses Ollama
on the local computer. The human summary is held out for scoring.

![Six charts comparing the reviewed summaries](results/booksum/preview.png)

## Run in VS Code on Windows

Open the project **folder** containing this README and the .vscode directory.
Install the recommended Microsoft Python and Python Debugger extensions.
Start the Ollama app. Press **Ctrl+Shift+D** and select a profile in the
**Run and Debug** dropdown. Click the green triangle or press **Ctrl+F5**.
The integrated terminal accepts Enter during the demo. Alternatively open
[run.py](run.py), click **Run Python File** at the top right and type a run number.
Both menus use the same [.vscode/launch.json](.vscode/launch.json) profiles.

### First setup on another PC

The recorded machine used Windows 11 Pro, Python 3.14.7 x64, Ollama 0.40.23,
an AMD Ryzen 7 7800X3D, 32 GB RAM and an AMD Radeon RX 9070 XT with 16 GB
VRAM (ROCm). Install Python with its launcher and [Ollama](https://ollama.com/).

1. Extract the entire folder to a writable location. In VS Code, use
   **Python: Select Interpreter** to choose a working Python 3.14 x64 installation.
2. Select **00 | Project Setup** under **Run and Debug** and press **Ctrl+F5**.
   Alternatively, open [setup.py](setup.py) and click **Run Python File**.
3. Wait for **Setup complete**. Choose one of the three video profiles below.
   They use the local .venv automatically. For individual scripts, select
   .venv/Scripts/python.exe as the interpreter after setup.

Setup creates or reuses .venv, installs requirements.txt, checks the local
Ollama service and starts it if necessary. It downloads gemma3:4b-it-qat
only if missing (about 4 GB), verifies the model and BookSum inputs, runs
the unit tests and sends a short test prompt to the local model.
You can repeat setup after an interruption. Keep .venv and runs local.

Initial downloads need internet access. Generation runs locally on port 11434.
If the model directory is customized, set OLLAMA_MODELS to the same models
folder as Ollama. The tokenizer reads the local GGUF v3 metadata.

### Video profiles

1. **Live demo** runs the baseline, both Map-Reduce sizes and ROUGE with Enter pauses.
2. **A1 - Remove one line** tests a temporary copy of the chunking code.
3. **D2 - Reverse roles** scores two sentences with reversed roles.

Each demo saves fresh results under runs/demo. See [DEMO.md](DEMO.md).

## Method and code walkthrough

1. [prepare_booksum.py](prepare_booksum.py) verifies the SHA-256 of
   [kmfoda/booksum](https://huggingface.co/datasets/kmfoda/booksum) test.csv.
   It selects the single non-aggregate record for book 174, chapter 2,
   source SparkNotes. It joins hard-wrapped lines within paragraphs. The
   chapter and the 300-word human reference come from separate fields.
   See [source metadata](data/booksum/source.json) and the
   [original BookSum project](https://github.com/salesforce/booksum).
   The submission includes the chapter and reference. If missing, setup
   runs this script to reconstruct them from the original CSV.
2. [gemma_tokens.py](gemma_tokens.py) reconstructs the Gemma SentencePiece
   tokenizer from the installed vocabulary, types and scores. Document
   counts exclude BOS and the chat template. [chunking.py](chunking.py)
   packs paragraphs without overlap, falling back to punctuation, words
   and finally character boundaries for overlong inputs. [main.py](main.py)
   checks both the size limits and exact reconstruction.
3. [summarization.py](summarization.py) contains all three prompt templates.
   Map processes each passage independently. Reduce joins the notes in
   source order. The 798 and 599 token note sets fit in one call. An
   oversized set raises an error. Recursive reduction is not implemented.
   The baseline takes a token prefix, including an unfinished sentence if
   necessary. It reserves space for instructions, 32 template tokens and
   512 output tokens. Only 1,398 source tokens fit in the recorded run.
4. [evaluation.py](evaluation.py) applies English Porter stemming with
   rouge-score 0.1.2 and saves precision, recall and F1 for unigrams,
   bigrams and the longest common subsequence (ROUGE-L).
5. [position_analysis.py](position_analysis.py) aggregates 12 manually
   selected facts. [position_probe.py](position_probe.py) varies the position
   of a target paragraph among fixed distractors. [hallucination_analysis.py](hallucination_analysis.py)
   checks 48 sentence annotations against the reviewed text fingerprints.
   These scripts aggregate manual judgments. New summaries require a new
   review of the fact labels and [sentence evidence](reviews/hallucination_labels.psv)
   before replacing [the fingerprint manifest](reviews/reviewed_texts.json).
6. [figures.py](figures.py) verifies the recorded F1 scores and makes PNG
   and SVG plots. [Tests](tests/) cover chunk boundaries, input budgets,
   incomplete responses, changed Map inputs and ROUGE arithmetic.

## Reproducibility

| Setting | Recorded value |
|---|---|
| Model tag and quantization | `gemma3:4b-it-qat`, Q4_0, 4.3B parameters |
| Ollama model ID | `d01ad0579247` |
| Maximum context reported by Ollama | 131,072 tokens |
| Active context | 2,048 tokens, chosen to study constrained input |
| Sampling | temperature 0.0, seed 42, top_k 64, top_p 0.95 |
| num_predict | Map 160, Reduce and baseline 512, position probe 24 |
| Stop sequence | Model default `<end_of_turn>` |
| Chunk limits | 512 and 1,024 tokens, zero overlap |

See [config.py](config.py) and the JSON reports under [outputs](outputs/booksum/).
Other generation settings use the recorded Ollama and model defaults.
Different hardware, builds or model digests can change outputs despite a fixed seed.
The Ollama Python client version and the Ollama server version are distinct.

## Recorded findings

| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Seconds | Facts / 12 |
|---|---:|---:|---:|---:|---:|
| Truncated baseline | 0.4318 | 0.0945 | 0.1916 | 3.425 | 3 |
| Map-Reduce 512 | 0.4480 | 0.1175 | 0.2079 | 12.687 | 8 |
| Map-Reduce 1024 | 0.4293 | 0.1035 | 0.2363 | 9.776 | 5 |

Times are single observations with separate Map and Reduce durations added.
The smaller chunks preserved more selected facts, yet 12 of 19 final sentences
contained a contradiction. The baseline saw only the first three selected
facts. The position test gave no clear evidence of a middle-specific deficit.
One chapter, post-hoc fact selection and a single manual review limit generalization.

[Experiment tables](results/booksum/experiment_tables.md) ·
[ROUGE scores](results/booksum/rouge_scores.csv) ·
[Position analysis](results/booksum/position_findings.md) ·
[Sentence review](results/booksum/hallucination_findings.md)
