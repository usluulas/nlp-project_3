"""Build English figures and tables offline from the reviewed BookSum run."""
import csv
import json
from math import isclose

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import OUTPUT, MODEL, NUM_CTX, REFERENCE, RESULTS
from evaluation import score_summary
from hallucination_analysis import review, aggregate
from position_analysis import FACTS, METHODS

FIGURES = RESULTS / "figures"
NAMES = ["Baseline", "MR 512", "MR 1024"]
COLORS = ["#63758C", "#007D77", "#3C52A3"]
INK = "#162B42"
GRAY = "#465F75"
METRICS = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
REGIONS = ["start", "middle", "end"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.labelcolor": GRAY, "svg.fonttype": "path"})


def read_json(filename):
    return json.loads((OUTPUT / filename).read_bytes())


def load_results():
    # review() checks the document, baseline input, Map notes and summary hashes.
    counts = aggregate(review())
    with (RESULTS / "fact_review.csv").open(encoding="utf-8") as f:
        facts = list(csv.DictReader(f))
    if [(int(r["source_line"]), "".join(r[m] for m in METHODS)) for r in facts] != [
            (line, labels) for line, _, labels, *_ in FACTS]:
        raise ValueError("Refresh fact_review.csv with position_analysis.py")
    with (RESULTS / "rouge_scores.csv").open(encoding="utf-8") as f:
        saved = {(r["method"], r["metric"]): float(r["f1"]) for r in csv.DictReader(f)}
    reference = REFERENCE.read_text(encoding="utf-8")
    baseline = read_json("baseline.json")
    rows = []
    for i, size in enumerate([None, 512, 1024]):
        final = read_json(f"reduce_{size}.json") if size else baseline
        stage = read_json(f"map_{size}.json") if size else None
        filename = f"final_summary_{size}.txt" if size else "baseline_summary.txt"
        if (final["summary"] != (OUTPUT / filename).read_text(encoding="utf-8")
                or final["model"] != MODEL or final["options"]["num_ctx"] != NUM_CTX):
            raise ValueError(f"Inconsistent run for {filename}")
        method = f"Map-Reduce {size}" if size else "Truncated Baseline"
        scores = score_summary(reference, final["summary"])
        if not all(isclose(v.fmeasure, saved[method, k]) for k, v in scores.items()):
            raise ValueError("Recompute scores with evaluation.py")
        key = f"final_{size}" if size else "baseline"
        regions = [sum(r[key] == "C" and r["region"] == g for r in facts) for g in REGIONS]
        visible = [sum(r[key] != "U" and r["region"] == g for r in facts) for g in REGIONS]
        chunks = [item["source_tokens"] for item in stage["summaries"]] if stage else []
        seconds = final["seconds"] + (stage["seconds"] if stage else 0)
        rows.append(dict(method=method, input_tokens=baseline["document_tokens"] if size else baseline["source_tokens"],
                         chunks=len(chunks), calls=len(chunks)+1,
                         map_seconds=stage["seconds"] if stage else "",
                         reduce_seconds=final["seconds"] if size else "",
                         total_seconds=round(seconds, 3), words=final["words"], summary_tokens=final["summary_tokens"],
                         **{k: round(v.fmeasure, 6) for k, v in scores.items()},
                         **dict(zip(REGIONS, regions)), facts=sum(regions),
                         **{g+"_visible": n for g, n in zip(REGIONS, visible)},
                         **{k: v for k, v in counts[i].items() if k != "method"}))
    return rows


def tables(rows):
    with (RESULTS / "experiment_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# BookSum experiment results", "",
             f"The Picture of Dorian Gray, Chapter 2 · {MODEL} · num_ctx {NUM_CTX}", ""]
    specs = [
        ("ROUGE F1 with English stemming", ["ROUGE-1", "ROUGE-2", "ROUGE-L", "Words"],
         ["rouge1", "rouge2", "rougeL", "words"]),
        ("Runtime in seconds", ["Input tokens", "Calls", "Map", "Reduce", "Total"],
         ["input_tokens", "calls", "map_seconds", "reduce_seconds", "total_seconds"]),
        ("Selected facts preserved", ["Start / 4", "Middle / 4", "End / 4", "Total / 12"],
         REGIONS + ["facts"]),
        ("Manual sentence review", ["Sentences", "Supported", "Contradicted", "Unsupported"],
         ["sentences", "supported", "contradicted", "unsupported"])]
    for title, headers, keys in specs:
        lines += ["## " + title, "", "| Method | " + " | ".join(headers) + " |",
                  "|---|" + "---:|" * len(keys)]
        for r in rows:
            values = [f"{r[k]:.4f}" if k.startswith("rouge") else str(r[k]) or "—" for k in keys]
            lines.append("| " + r["method"] + " | " + " | ".join(values) + " |")
        lines.append("")
    lines += ["Times are single observations. Map and Reduce were timed separately and summed.",
              "The baseline uses one call. Input tokens count source text before instructions.",
              "The baseline could see three start facts and no middle or end facts.",
              "The twelve facts were selected after inspecting outputs. Coverage does not isolate position bias.",
              "A sentence may preserve a selected fact and contradict another detail.",
              "Counts apply only to this chapter. See position_findings.md and hallucination_findings.md."]
    (RESULTS / "experiment_tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE6EB", lw=.8)


def bars(ax, labels, values, colors, ticks, texts):
    style(ax)
    ax.set_xticks(ticks)
    ax.set_xlim(0, max(ticks)*1.12)
    ax.barh(labels, values, color=colors, height=.48)
    ax.invert_yaxis()
    for i, (v, label) in enumerate(zip(values, texts)):
        ax.text(v+max(ticks)*.02, i, label, va="center", weight="bold")


def draw(ax, i, rows):
    def col(k):
        return [r[k] for r in rows]
    if i == 0:
        style(ax)
        ax.grid(False)
        ax.grid(axis="y", color="#DFE6EB")
        ax.set_ylim(0, .61)
        ax.set_yticks(np.arange(0, .51, .1))
        ax.set_xticks(range(3), METRICS)
        for j, r in enumerate(rows):
            vals = [r[k] for k in ("rouge1", "rouge2", "rougeL")]
            b = ax.bar(np.arange(3)+(j-1)*.29, vals, width=.26, color=COLORS[j], label=NAMES[j])
            ax.bar_label(b, fmt="%.4f", padding=3, fontsize=9)
        ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10)
    elif i == 1:
        vals = col("total_seconds")
        bars(ax, NAMES, vals, COLORS, range(0,16,3), [f"{v:.3f} s" for v in vals])
    elif i == 2:
        vals = col("chunks")[1:]
        bars(ax, ["512 tokens", "1,024 tokens"], vals, COLORS[1:], range(0,21,4), vals)
    elif i == 3:
        vals = col("facts")
        bars(ax, NAMES, vals, COLORS, range(0,13,2), [f"{n}/12  ({n/12:.0%})" for n in vals])
    elif i == 4:
        ax.set_axis_off()
        ax.set_xlim(-1.2,3)
        ax.set_ylim(3, -.65)
        for j, title in enumerate(["Beginning", "Middle", "End"]):
            ax.text(j+.5, -.25, title, ha="center", weight="bold")
        for y, r in enumerate(rows):
            ax.text(-.08,y+.5,NAMES[y], va="center", ha="right", weight="bold")
            for x, key in enumerate(REGIONS):
                n = r[key]
                fill = ["#E9EDF1","#C4DFDA","#82C4BC","#237F78","#005D59"][n]
                ax.add_patch(plt.Rectangle((x,y),1,1,facecolor=fill,ec="white",lw=3))
                label = f"{n} / 4" if r[key+"_visible"] else "Unseen"
                ax.text(x+.5,y+.5,label,ha="center",va="center",color="white" if n>=3 else INK,weight="bold")
    else:
        style(ax)
        ax.grid(False)
        ax.set_xlim(0,100)
        ax.set_xticks([])
        ax.set_ylim(2.6,-1)
        left = np.zeros(3)
        labels = [f"{name}   (n={r['sentences']})" for name,r in zip(NAMES,rows)]
        for key, color in zip(["supported","contradicted","unsupported"],["#007D77","#A53C4C","#EFC66A"]):
            widths = np.array(col(key))*100/np.array(col("sentences"))
            b = ax.barh(labels,widths,left=left,height=.56,color=color,label=key.capitalize())
            ax.bar_label(b,labels=col(key),label_type="center",weight="bold",
                         color=INK if key=="unsupported" else "white")
            left += widths
        ax.legend(loc="upper center",ncol=3,fontsize=10,frameon=False,columnspacing=1.2)


PANELS = [
    ("rouge", "ROUGE F1 scores", "One human reference summary  ·  English stemming enabled"),
    ("runtime", "Summarization time", "Single run in seconds  ·  Map and Reduce times added together"),
    ("chunks", "Chunks per chapter", "7,219 source tokens  ·  No overlap between chunks"),
    ("facts", "Key facts retained", "12 manually selected facts  ·  Missing and incorrect facts score zero"),
    ("regions", "Fact retention by source position", "Four facts per region  ·  Baseline saw only three beginning facts"),
    ("consistency", "Sentence-level factual consistency", "Bar width shows share of sentences  ·  Labels show sentence counts"),
]


def panels(rows, indices, overview=False):
    fig = plt.figure(figsize=(15.6, 13.6) if overview else (7.8, 4.5))
    if overview:
        fig.text(.028,.958,"BookSum   /   Chapter 2 of The Picture of Dorian Gray",size=22,weight="bold")
        fig.text(.028,.93,f"{MODEL}    ·    Context window {NUM_CTX:,} tokens    ·    MR = Map-Reduce with a 512 or 1,024 token chunk limit",color=GRAY,size=12)
    for i in indices:
        x = (i%2)*.5 if overview else 0
        y = (2-i//2)*.30 if overview else 0
        w, h = (.5,.30) if overview else (1,1)
        _, title, caption = PANELS[i]
        fig.text(x+.055*w,y+.875*h,f"{i+1:02d}",color=COLORS[1],weight="bold",size=14)
        fig.text(x+.125*w,y+.875*h,title,weight="bold",size=16)
        fig.text(x+.055*w,y+.795*h,caption,color=GRAY,size=10.5)
        margin = [.12,.20,.20,.20,.04,.275][i]
        ax = fig.add_axes([x+margin*w,y+.13*h,(.95-margin)*w,.59*h])
        draw(ax,i,rows)
    if overview:
        fig.savefig(RESULTS/"overview.png",dpi=150)
        fig.savefig(RESULTS/"preview.png",dpi=82)
    else:
        for extension in ("png","svg"):
            fig.savefig(FIGURES/f"{i+1:02d}_{PANELS[i][0]}.{extension}",dpi=300)
    plt.close(fig)


def main():
    rows = load_results()
    FIGURES.mkdir(parents=True, exist_ok=True)
    tables(rows)
    for i in range(len(PANELS)):
        panels(rows,[i])
    panels(rows,range(len(PANELS)),True)
    print("Saved tables and figures in", RESULTS)


if __name__ == "__main__":
    main()
