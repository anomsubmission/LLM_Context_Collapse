"""Render final supplementary tables from immutable, reviewed analysis outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "revision/four_day_revision/analysis"
SOURCES: dict[str, str] = {}


def load(rel: str):
    path = ANALYSIS / rel
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def rows(rel: str):
    path = ANALYSIS / rel
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return list(csv.DictReader(path.open()))


def pct(x, digits=2):
    return f"{100 * float(x):.{digits}f}"


def interval(item):
    return f"{pct(item['estimate'])} [{pct(item['ci_low'])}, {pct(item['ci_high'])}]"


def table(caption, label, columns, header, body):
    return "\n".join([
        r"\begin{table}[p]", r"\centering",
        "\\caption{" + caption + "}", "\\label{" + label + "}",
        r"\footnotesize", r"\begin{adjustbox}{max width=\textwidth}",
        "\\begin{tabular}{" + columns + "}", r"\toprule", header + r" \\",
        r"\midrule", *[r + r" \\" for r in body], r"\bottomrule",
        r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", "",
    ])


generation = rows("generation_20261106T032614Z/results/accuracy_by_block.csv")
gen_contrasts = rows("generation_20261106T032614Z/results/prespecified_contrasts.csv")
base = load("scoring_readouts_20261106T143206Z/base_results/analysis.json")
joint = load("scoring_readouts_20261106T143206Z/joint_results/analysis.json")
curves = rows("full_curves_20261106T230638Z/results/curves.csv")
formats = load("format_transfer_20261106T230827Z/execution/format_comparison_results/analysis.json")
transfer = load("format_transfer_20261106T230827Z/execution/transfer_results/analysis.json")
baseline_source = ROOT / "revision/w2_confirmation_completion/20261104T141837Z/independent_audit.json"
SOURCES[str(baseline_source.relative_to(ROOT))] = hashlib.sha256(baseline_source.read_bytes()).hexdigest()
baseline500 = json.loads(baseline_source.read_text())

parts = [r"\begingroup"]

body = []
for c in baseline500["curve"]:
    draws = list(c["draw_accuracies"].values())
    body.append(" & ".join([str(c["k"]), pct(c["accuracy"]),
                            pct(c["balanced_accuracy"]),
                            f"{pct(min(draws))}--{pct(max(draws))}",
                            str(c["n_invalid"]), str(c["n_predictions"])]))
parts.append(table(
    r"\textbf{Separate 500-query behavioural confirmation curve.} Llama-3.1-8B-Instruct on AG News, native template, BF16, greedy generation and strict complete-output parsing. Nonzero $K$ uses five shared demonstration draws; $K=0$ is evaluated once per query. The gold counts are 117 Business, 119 Sci/Tech, 143 Sports and 121 World, giving a 28.60\% majority baseline (uniform chance 25.00\%). The prespecified zero-shot-minus-$K=16$ contrast is 44.80 percentage points, with 95\% crossed query/draw bootstrap interval $[34.92,55.12]$ (2,000 resamples; five draw clusters). Across the curve, 24 of 18,000 outputs are invalid; no prompt is truncated or rejected. Draw ranges are descriptive, not confidence intervals. This 500-query cohort is distinct from both the 200-query controlled panel and the 100-query development panels.",
    "stab:baseline500", "rrrrrr",
    r"$K$ & Accuracy (\%) & Balanced accuracy (\%) & Draw range (\%) & Invalid & Outputs", body))

g = {(r["arm"], int(r["block"]), int(r["K"])): r
     for r in generation if r["phase"] == "after"}
descriptions = {
    "A": r"$K=8$, gold, whole prompt",
    "B": r"$K=8$, gold, query label",
    "C": r"$K=0$, gold, query label",
    "D": r"$K=8$, shuffled query label",
}
body = [r"Untreated & -- & 85.00 / 46.30 & 85.00 / 46.30 & 85.00 / 46.30 & 85.00 / 46.30 & 0.00 / 0.00"]
for arm in "ABCD":
    bvalues = [pct(g[arm, b, 0]["accuracy"]) + " / " + pct(g[arm, b, 16]["accuracy"]) for b in range(3)]
    means = [sum(float(g[arm, b, k]["accuracy"]) for b in range(3)) / 3 for k in [0, 16]]
    invalid = [sum(float(g[arm, b, k]["invalid_rate"]) for b in range(3)) / 3 for k in [0, 16]]
    body.append(" & ".join([arm, descriptions[arm], *bvalues,
                            " / ".join(map(pct, means)), " / ".join(map(pct, invalid))]))
parts.append(table(
    r"\textbf{Controlled adaptation on AG News.} Each accuracy entry gives $K=0$ / $K=16$ in percent; the final column gives invalid-output percentages in the same order. Three independent calibration/training blocks are paired across arms; draws within a block are repeated evaluations of one adapter. The common untreated model is shown once and is not three independent baseline models. All 200 queries are shared across conditions, with five demonstration draws at $K=16$ and one zero-shot output per query. A has 200/200 invalid zero-shot outputs in each block; B block 1 has 1/200, and all remaining B/C/D zero-shot and all $K=16$ cells have no invalid outputs. Invalid outputs receive zero credit. The equal-weight mean retains all three adapters.",
    "stab:final_training", "llccccc",
    r"Arm & Training input / loss & Block 0 & Block 1 & Block 2 & Mean accuracy & Mean invalid (\%)", body))

names = {
    "A_vs_untreated_K16": "A minus untreated, $K=16$",
    "A_vs_untreated_K0": "A minus untreated, $K=0$",
    "B_vs_C_K16": "B minus C, $K=16$",
    "B_vs_C_K0": "B minus C, $K=0$",
    "B_vs_D_K16": "B minus D, $K=16$",
    "B_vs_D_K0": "B minus D, $K=0$",
    "B_vs_C_K0_adjusted_K16": "B minus C, zero-shot-adjusted",
    "B_vs_D_K0_adjusted_K16": "B minus D, zero-shot-adjusted",
    "A_vs_untreated_K0_adjusted_K16": "A minus untreated, zero-shot-adjusted",
}
body = [" & ".join([names[r["contrast"]], f"{float(r['effect_pp']):.2f}",
                      f"[{float(r['ci_low_pp']):.2f}, {float(r['ci_high_pp']):.2f}]",
                      *[f"{float(r[f'block{b}_pp']):.2f}" for b in range(3)]]) for r in gen_contrasts]
parts.append(table(
    r"\textbf{Paired controlled-adaptation effects.} Values are percentage points. The zero-shot-adjusted contrast is $(a_X(16)-a_X(0))-(a_Y(16)-a_Y(0))$. Intervals are pointwise 95\% crossed query/draw/training-block percentile bootstrap intervals (2,000 resamples). Three training blocks and five draws limit coverage; intervals do not establish equivalence or general preservation. A's large zero-shot-adjusted value reflects its zero-shot output-format cost and is not evidence of selective repair.",
    "stab:final_training_contrasts", "lrrrrr",
    r"Contrast & Mean & 95\% interval & Block 0 & Block 1 & Block 2", body))

readout_names = {"generated_label": "Strict generation", "raw_complete_label_likelihood": "Raw label likelihood", "calibrated_complete_label_likelihood": "Calibrated label likelihood"}
b = {(c["readout"], c["K"]): c for c in base["cells"]}
a = {(c["readout"], c["K"]): c for c in joint["A_cells"] if c["block"] == "equal_weight_all_three"}
body = [" & ".join([label, *[pct(b[key, k]["accuracy"]) for k in [0, 16, 32]],
                           *[pct(a[key, k]["accuracy"]) for k in [0, 16]]]) for key, label in readout_names.items()]
parts.append(table(
    r"\textbf{Readout-specific accuracy on the same 200 held-out AG News queries.} Values are percent. Untreated cells use five draws at nonzero $K$; A columns are equal-weight means over all three adapters. Complete-label likelihood compares the full allowed label strings, without length normalization, and is not unconstrained generation. Calibrated likelihood uses each model's own content-free priors. Untreated calibrated minus raw likelihood at $K=16$ is $+42.60$ points $[33.40,51.50]$; for A the corresponding primary contrast is $+0.20$ $[-3.07,4.17]$. A minus untreated calibrated likelihood at $K=16$ is a distinct contrast: $+16.27$ $[9.50,23.93]$. A's zero-shot generation is entirely invalid despite retained restricted-label discrimination; the strict generation endpoint is unchanged.",
    "stab:final_readouts", "lrrrrr",
    r"Readout & Untreated $K=0$ & $K=16$ & $K=32$ & A $K=0$ & A $K=16$", body))

body = []
labels = ["World", "Sports", "Business", "Sci/Tech"]
for cell in base["confusions"]:
    if cell["readout"] != "generated_label":
        continue
    counts = {(r["gold"], r["prediction"]): r["n"] for r in cell["counts"]}
    assert all(counts[gold, None] == 0 for gold in labels)
    for gold in labels:
        body.append(" & ".join([str(cell["K"]), gold,
                                 *[str(counts[gold, pred]) for pred in labels]]))
parts.append(table(
    r"\textbf{Untreated generated-label confusions on the 200-query AG News panel.} Entries count outputs. Zero-shot rows total 200 outputs; rows at each nonzero $K$ total 1,000 outputs from the same queries across five draws. All outputs are valid under the complete-output parser. Gold counts are 55 World, 46 Sports, 49 Business and 50 Sci/Tech, giving a 27.50\% majority baseline. World accounts for 50/200 zero-shot predictions, 761/1,000 at $K=16$ and 744/1,000 at $K=32$. This concentration describes an output bias and does not identify a causal capacity limit.",
    "stab:final_confusions", "rlrrrr",
    r"$K$ & Gold label & Predicted World & Sports & Business & Sci/Tech", body))

c = {(r["model_state"], int(r["K"])): r for r in curves}
body = []
for k in [0, 1, 2, 4, 8, 16, 32, 64]:
    mean = c["A_equal_weight_mean", k]
    body.append(" & ".join([str(k), pct(c["base", k]["accuracy"]),
        *[pct(c[f"A_block_{b}", k]["accuracy"]) for b in range(3)],
        pct(mean["accuracy"]), f"[{pct(mean['ci_low'])}, {pct(mean['ci_high'])}]", pct(mean["invalid_rate"])]))
parts.append(table(
    r"\textbf{Full strict-generation curves for all three whole-prompt adapters.} Percent accuracy on 100 AG News development queries with three shared draws per nonzero $K$. These queries are distinct from the 200-query primary panel; the curves are descriptive. Intervals for the mean resample queries, draws and training blocks. Untreated output is valid at every $K$; the final column gives A's equal-weight invalid-output percentage. Zero-width intervals at all-zero endpoints do not imply a population guarantee. Improvement at $K\geq8$ coexists with severe small-$K$ formatting costs and variation between training blocks.",
    "stab:final_curves", "rrrrrrrr",
    r"$K$ & Untreated & A0 & A1 & A2 & A mean & Mean 95\% interval & A invalid (\%)", body))

format_names = {"instruct_native": "Instruct / native", "instruct_common": "Instruct / common", "hermes_native": "Hermes-3 / native", "hermes_common": "Hermes-3 / common", "base_common": "Base / common"}
# Use declared model identifiers from the completed analysis, preserving their order.
models = list(dict.fromkeys(c["model"] for c in formats["cells"]))
f = {(c["model"], c["K"]): c for c in formats["cells"]}
body = []
for model in models:
    label = format_names.get(model, model.replace("_", " "))
    body.append(" & ".join([label, *[pct(f[model, k]["accuracy"]) + " / " + pct(f[model, k]["invalid_rate"]) for k in [0, 16, 32]]]))
parts.append(table(
    r"\textbf{Checkpoint and prompt-format comparison.} Each entry is strict-generation accuracy / invalid-output percentage on the same 200 AG News queries and five draws per nonzero $K$. Common prompts have identical serialized text and input token IDs across the three checkpoints. Native-format differences describe the checkpoint/template pair. Common-format output is entirely invalid for both post-trained checkpoints, and for the base at nonzero $K$; these cells therefore do not isolate an alignment-stage effect or underlying classification capacity. All streams use BF16, greedy generation and the same complete-output parser.",
    "stab:final_formats", "lrrr",
    r"Checkpoint / format & $K=0$ & $K=16$ & $K=32$", body))

t = {(c["model"], c["K"]): c for c in transfer["cells"]}
body = []
for model in list(dict.fromkeys(c["model"] for c in transfer["cells"])):
    label = model.replace("_block_", " / block ").replace("_equal_weight_all_three", " / mean")
    body.append(" & ".join([label, pct(t[model, 0]["accuracy"]), pct(t[model, 0]["invalid_rate"]),
                            pct(t[model, 16]["accuracy"]), pct(t[model, 16]["invalid_rate"])]))
parts.append(table(
    r"\textbf{SST2 transfer for every AG News-trained adapter.} Accuracy and invalid-output percentages on 100 SST2 validation queries, with three shared demonstration draws at $K=16$ and one zero-shot output per query. Adapter selection and training use AG News only. The untreated baseline is shared across all comparisons. A's zero-shot costs differ markedly across blocks; B's $K=16$ improvement over untreated is $+6.11$ points $[1.33,12.44]$, while its zero-shot change is $-0.33$ $[-2.67,1.67]$. A's $K=16$ change is $-2.00$ $[-14.89,7.34]$. Pointwise crossed-bootstrap intervals reflect this small single-task transfer panel and do not establish general retention or noninferiority.",
    "stab:final_transfer", "lrrrr",
    r"Model & $K=0$ accuracy & $K=0$ invalid & $K=16$ accuracy & $K=16$ invalid", body))

parts.append(r"\endgroup")
(OUT / "final_supplement_tables.tex").write_text("\n".join(parts) + "\n")
(OUT / "supplement_table_sources.json").write_text(json.dumps(SOURCES, indent=2) + "\n")
print("Generated final_supplement_tables.tex from", len(SOURCES), "immutable analysis files")
