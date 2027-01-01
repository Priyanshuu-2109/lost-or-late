"""The exploratory analysis in docs/extra_analysis_plan.md. Reads saved scores only; it runs no model.

It repeats the main test on two groups of test questions: right in English, and the rest.
"""
from src.analysis import main_test, read_lines, show
from src.data import ROOT, read_json, write_json

MEASURES = ["A", "B", "B wrong word", "C", "C equal depth", "C wrong word", "B minus wrong word", "Late effect"]


def main():
    frozen = read_json(ROOT / "config/frozen.json")
    cfg = frozen["config"]
    rows = read_lines(ROOT / "results/scores_test.jsonl")
    right = {r["id"] for r in rows if r["run"] == "english" and r["correct"] == 1}
    groups = {"All test questions (main test)": rows,
              "Right in English": [r for r in rows if r["id"] in right],
              "Wrong in English": [r for r in rows if r["id"] not in right]}
    out = {name: main_test(group, frozen, cfg) for name, group in groups.items()}
    write_json(ROOT / "results/extra_analysis.json", out)

    def row(label, cell):
        return f"| {label} | " + " | ".join(cell(o) for o in out.values()) + " |"

    lines = ["## Extra analysis (exploratory)", "",
             "Planned in `docs/extra_analysis_plan.md` before any result existed. It cannot change the main conclusion.", "",
             "| | " + " | ".join(out) + " |", "|---|" + "---|" * len(out),
             row("Questions", lambda o: str(o["n"]))]
    for run in ("english", "devanagari", "romanized"):
        lines.append(row(f"Accuracy, {run}", lambda o: f"{o['accuracy'][run]:.1%}"))
    lines += [row("Accuracy gap (points)", lambda o: show(o["accuracy_gap"], 1, 100)),
              row("Margin gap", lambda o: show(o["gap"])),
              row("Gap unstable", lambda o: "yes" if o["unstable"] else "no")]
    for name in MEASURES:
        lines.append(row(name, lambda o: show(o["effects"][name])))
    lines += [row("Output of the decision rule", lambda o: o["conclusion"]), "",
              "The groups are defined by English accuracy, so that row is 100% or 0% by construction. "
              "Differences between the groups were not tested."]
    text = "\n".join(lines) + "\n"
    (ROOT / "results/extra_analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
