"""Count factual error types per system and make the tables and figure for the report.

Run from the repository root:
    pip install pandas scipy matplotlib
    python error_analysis/error_analysis.py

If "corrected_labels" is filled in for a row, it replaces the first-pass label
(comma-separated label names, or "none").
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

# The four categories used to build the Extension 2 negatives.
TEAM_TYPES = ["Entity", "Negation", "Circumstance", "Coreference"]
FACTUAL = TEAM_TYPES + ["Other action", "Out-of-dialogue", "Discourse link"]
OTHER = ["Omission", "Form"]
HERE = Path(__file__).resolve().parent
MARGIN_RUN = HERE.parent / "results/ext2-controlled-margin-03/step-15000/test_by_id.jsonl"

BASELINE = "MLE (BART-large, 14,731 dialogues)"
MARGIN = "MarginContrast (BART-large, 300 dialogues)"
MLE_S = "MLE (BART-base, 159 dialogues, seed 42)"
SEQ_S = "SeqDistill (BART-base, 159 dialogues, seed 42)"
PAIR_S = "PairContrast (BART-base, 159 dialogues, seed 42)"
SHORT = {BASELINE: "MLE large", MARGIN: "MarginContrast large", MLE_S: "MLE base",
         SEQ_S: "SeqDistill base", PAIR_S: "PairContrast base"}
PANELS = [("Extension 2 against the baseline", [BASELINE, MARGIN]),
          ("Extension 1", [MLE_S, SEQ_S, PAIR_S])]
COLORS = {BASELINE: "#8a8984", MARGIN: "#257de0", MLE_S: "#8a8984", SEQ_S: "#00b894", PAIR_S: "#f47230"}


def final_labels(row):
    text = row["corrected_labels"].strip() or row["labels"]
    labels = [x.strip() for x in text.split(",") if x.strip() and x.strip().lower() != "none"]
    unknown = set(labels) - set(FACTUAL + OTHER)
    if unknown:
        raise ValueError(f"Unknown label {unknown} for dialogue {row['dialogue_id']}")
    return labels


def paired_test(df, a, b, column):
    """McNemar exact test on the same dialogues: (only a wrong, only b wrong, p)."""
    x = df[df.system == a].set_index("dialogue_id")[column]
    y = df[df.system == b].set_index("dialogue_id")[column]
    only_a, only_b = int((x & ~y).sum()), int((~x & y).sum())
    p = stats.binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def agreement(df):
    """Agreement between the first labels and the blind human check ("error" / "no error")."""
    both = df[df["checked_by_human"].isin(["error", "no error"])]
    first = both["labels"].map(lambda text: any(x.strip() in FACTUAL for x in text.split(",")))
    human = both["checked_by_human"] == "error"
    observed = (first == human).mean()
    expected = first.mean() * human.mean() + (1 - first.mean()) * (1 - human.mean())
    return int((first == human).sum()), len(both), (observed - expected) / (1 - expected)


def draw(counts, n, path):
    types = FACTUAL
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.6), sharex=True, sharey=True)
    for ax, (title, systems) in zip(axes, PANELS):
        height = 0.8 / len(systems)
        for k, system in enumerate(systems):
            y = [i + (k - (len(systems) - 1) / 2) * height for i in range(len(types))]
            values = [counts.loc[t, system] for t in types]
            ax.barh(y, values, height=height * 0.88, color=COLORS[system], label=SHORT[system])
            for yy, v in zip(y, values):
                ax.text(v + 0.4, yy, str(v), va="center", fontsize=6.5, color="#333333")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_yticks(range(len(types)), types, fontsize=8)
        ax.set_xlim(0, 33)
        ax.set_xlabel(f"Summaries with this error, out of {n}", fontsize=8)
        ax.tick_params(axis="both", length=0, labelsize=8)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.set_xticks([])
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)


def latex_table(counts, any_error):
    systems = list(SHORT)
    lines = [r"\begin{tabular}{l" + "r" * len(systems) + "}", r"\hline",
             "Error type & " + " & ".join(SHORT[s] for s in systems) + r" \\", r"\hline"]
    for t in FACTUAL:
        lines.append(t + " & " + " & ".join(str(counts.loc[t, s]) for s in systems) + r" \\")
    lines.append(r"\hline")
    lines.append("Any factual error & " + " & ".join(str(any_error[s]) for s in systems) + r" \\")
    for t in OTHER:
        lines.append(t + " (not factual) & " + " & ".join(str(counts.loc[t, s]) for s in systems) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=HERE / "error_annotations.csv")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.labels, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["alignscore"] = df["alignscore"].astype(float)
    df["final"] = df.apply(final_labels, axis=1)
    for name in FACTUAL + OTHER:
        df[name] = df["final"].apply(lambda labels: name in labels)
    df["factual"] = df[FACTUAL].any(axis=1)

    counts = df.groupby("system")[FACTUAL + OTHER].sum().T[list(SHORT)]
    any_error = df.groupby("system")["factual"].sum()
    print(counts.rename(columns=SHORT).to_string())
    print("\nAny factual error:", {SHORT[s]: int(any_error[s]) for s in SHORT})
    checked = int((df["checked_by_human"].str.strip() != "").sum())
    judged = (df["checked_by_human"].str.strip() != "") | (df["final_decision_by_human"].str.strip() != "")
    print(f"Rows in the blind random check: {checked}; rows judged by a person in total: {int(judged.sum())} of {len(df)}")

    if checked:
        same, total, kappa = agreement(df)
        print(f"Blind random check, factual error or not: {same} of {total} agree, kappa={kappa:.2f}")

    print("\nPaired tests (only first wrong, only second wrong, p):")
    for a, b in [(BASELINE, MARGIN), (MLE_S, SEQ_S), (MLE_S, PAIR_S), (SEQ_S, PAIR_S)]:
        for t in ["factual"] + FACTUAL:
            only_a, only_b, p = paired_test(df, a, b, t)
            print(f"  {SHORT[a]} vs {SHORT[b]} | {t}: {only_a}, {only_b}, p={p:.4f}")

    ok, wrong = df[~df.factual].alignscore, df[df.factual].alignscore
    print("\nAlignScore AUC:", round(stats.mannwhitneyu(ok, wrong).statistic / len(ok) / len(wrong), 3))
    bands = pd.cut(df.alignscore, [-0.01, 0.5, 0.8, 0.95, 1.01])
    print(df.groupby(bands, observed=True).factual.agg(["sum", "count", "mean"]).round(3).to_string())

    if MARGIN_RUN.exists():
        rows = [json.loads(line) for line in MARGIN_RUN.open(encoding="utf-8")]
        ids = [r["id"] for r in rows if len(re.findall(r"\w+", r["prediction"])) > 100]
        print(f"\nCollapsed MarginContrast summaries: {len(ids)} of {len(rows)}:", ", ".join(ids))

    counts.rename(columns=SHORT).to_csv(args.out / "error_types.csv")
    (args.out / "error_types.tex").write_text(latex_table(counts, any_error), encoding="utf-8")
    draw(counts, df["dialogue_id"].nunique(), args.out / "error_types")
    print("\nSaved the table and figure to", args.out)


if __name__ == "__main__":
    main()
