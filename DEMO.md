# Live test checklist

## Before recording

* Complete the README setup. Start Ollama and open the project folder in VS Code.
* Use a large terminal with line wrapping. Clear unrelated windows and notifications.
* Keep the screen and microphone on. Show your face at the start of the video.
* Use the exact model, tag and generation settings from the report. The demo
  checks the installed model ID and quantization before making a generation call.

## On camera

In **Run and Debug** (Ctrl+Shift+D), select **Video | Live demo (Enter to advance)**.
Press Ctrl+F5. Keep recording continuously through the score table. Use Enter
in the integrated terminal to advance while explaining the output.

| Stop | What to show | Suggested time |
|---|---|---:|
| 1 | Chapter 2, 7,219 tokens, 2,048 context, local model and settings | 30 s |
| 2 | Baseline, the opening 1,398 tokens, why later events are unavailable | 30 s |
| 3 | 512-token limit, 17 passages. Scroll up to show at least three Map outputs. Return to the bottom. | 45 s |
| 4 | First Reduce output. Identify a retained event and a possible attribution error. | 30 s |
| 5 | 1,024-token limit, eight passages from the identical chapter. Inspect the notes. | 40 s |
| 6 | Second Reduce output. Compare the treatment of the portrait. | 30 s |
| End | Show all nine F1 values, the signed changes and measured times. | 45 s |

Allow around five minutes including generation. Use your own words. Avoid a
prepared answer. Do not cut or speed up live generation. The two runs use
the same full chapter so the 300-word human reference covers both inputs.
Only the baseline sees a truncated prefix. A positive delta favors 1,024.
Use the actual scores on screen. Distinguish lexical overlap from factual accuracy.

## Defense experiments

During A1, show the overflow branch of chunking.py and predict what happens
when the append is removed from a temporary copy.

Select **Video | A1 - Remove one line** and press Ctrl+F5.

During D2, select **Video | D2 - Reverse roles** and press Ctrl+F5.
Compare the two sentences and explain why the unigram score stays high.

## Timing

Before the baseline, the demo unloads the selected Gemma model if it is
already running. Avoid other requests to this model during the demonstration.
The baseline time includes loading the model. After generating and scoring
all three summaries, the demo compares the nine live F1 values with the
recorded CSV. This check never replaces a generated summary or a score.
Different hardware or software can still change the results.

If Reduce hits the 512-token output limit, the program discards the partial
text and retries once with the same notes and settings, asking for at most
200 words. The terminal announces this change. The Reduce JSON records
the actual prompt and retried_after_length. Timing includes both attempts.
Mention the retry when comparing live scores with the original report.

One local run took 31.9 seconds
inside the demo, excluding interpreter startup and imports. Its first call
included 5.528 seconds of model loading. Compare Map-Reduce stage times
separately from any speaking pauses and model startup. Each invocation
creates a new folder with chunks, notes, summaries, ROUGE CSV and run metadata.
No recorded summaries are read for generation. The separate video walkthrough
and defense sections still count toward the 30-minute limit.
