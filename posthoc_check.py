"""A check made after the results were known. Reads saved scores only; it runs no model.

It asks whether the margin gained in the main test came with more right answers, or only with less confident ones.
Writes results/posthoc_check.json and results/posthoc_check.md.
"""
import numpy as np

from src.analysis import interval, read_lines, resample_weights, show
from src.data import ROOT, read_json, write_json

RUNS = ["devanagari", "romanized", "A_16", "B_16", "Bwrong_16", "C_13_2", "C_2_2", "Cwrong_13_2", "D_13_2", "D_2_2"]
PAIRS = [("devanagari", "romanized"), ("A_16", "romanized"), ("B_16", "romanized"), ("Bwrong_16", "romanized"),
         ("B_16", "Bwrong_16"), ("C_13_2", "romanized"), ("D_13_2", "devanagari")]


def main():
    cfg = read_json(ROOT / "config/frozen.json")["config"]
    by_id = {}
    for row in read_lines(ROOT / "results/scores_test.jsonl"):
        by_id.setdefault(row["id"], {})[row["run"]] = row
    questions = [q for q in by_id.values() if all(r in q for r in RUNS)]
    correct = {r: np.array([q[r]["correct"] for q in questions], dtype=float) for r in RUNS}
    margin = {r: np.array([q[r]["margin"] for q in questions], dtype=float) for r in RUNS}
    lead = {r: np.array([np.diff(np.sort(q[r]["scores"])[-2:])[0] for q in questions]) for r in RUNS}
    weights = resample_weights(len(questions), cfg["n_resamples"], cfg["seed"])

    def difference(table, x, y):
        d = table[x] - table[y]
        return interval(d.mean(), weights @ d)

    gap, gaps = (margin["devanagari"] - margin["romanized"]).mean(), weights @ (margin["devanagari"] - margin["romanized"])
    parts = {"romanized part": margin["C_13_2"] - margin["C_2_2"], "devanagari part": margin["D_2_2"] - margin["D_13_2"]}
    out = {"n": len(questions),
           "accuracy": {r: float(correct[r].mean()) for r in RUNS},
           "lead": {r: float(lead[r].mean()) for r in RUNS},
           "accuracy_change": {f"{x} minus {y}": difference(correct, x, y) for x, y in PAIRS},
           "lead_change": {f"{x} minus {y}": difference(lead, x, y) for x, y in PAIRS},
           "late_effect_parts": {k: interval(d.mean() / gap, (weights @ d) / gaps) for k, d in parts.items()}}
    write_json(ROOT / "results/posthoc_check.json", out)
    lines = ["## Check made after the results (exploratory)", "",
             "*Lead* is the top option's score minus the second option's: how sure the model is, right or wrong.", "",
             "| Change | Right answers (points) | Lead |", "|---|---|---|"]
    for x, y in PAIRS:
        k = f"{x} minus {y}"
        lines.append(f"| {k} | {show(out['accuracy_change'][k], 1, 100)} | {show(out['lead_change'][k])} |")
    lines += ["", "| Late effect, split | Share of the gap |", "|---|---|"]
    lines += [f"| {k} | {show(v)} |" for k, v in out["late_effect_parts"].items()]
    text = "\n".join(lines) + "\n"
    (ROOT / "results/posthoc_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
