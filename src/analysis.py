"""Recovery, intervals, the decision rule, figures and the report. Reads only saved files."""
import csv
import json
from pathlib import Path

import numpy as np

from src.data import ROOT, read_json, write_json

NOT_RUN = "Not run yet"
START, END = "<!-- results:start -->", "<!-- results:end -->"


# ---------- saved scores ----------

def read_lines(path):
    """Rows of a .jsonl file. A half-written last line (an interrupted run) is ignored."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                rows.append(json.loads(line))
    return rows


def score_table(rows, runs, ids=None):
    """{run: margins}, {run: correct}, over the questions that have every requested run."""
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], {})[row["run"]] = row
    keep = [i for i in (ids or by_id) if all(r in by_id.get(i, {}) for r in runs)]
    margins = {r: np.array([by_id[i][r]["margin"] for i in keep], dtype=float) for r in runs}
    correct = {r: np.array([by_id[i][r]["correct"] for i in keep], dtype=float) for r in runs}
    return margins, correct, keep


# ---------- intervals ----------

def resample_weights(n, times, seed):
    """Each row says how often each question was drawn, divided by n."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=times) / n


def interval(value, samples):
    good = samples[np.isfinite(samples)]
    low, high = np.percentile(good, [2.5, 97.5]) if len(good) else (np.nan, np.nan)
    return {"value": float(value), "low": float(low), "high": float(high)}


def recovery_term(run):
    return {run: 1, "romanized": -1}


def late_term(s, t):
    return {f"C_{s}_{t}": 1, f"C_{t}_{t}": -1, f"D_{s}_{t}": -1, f"D_{t}_{t}": 1}


def effects(margins, terms, cfg):
    """Each term is a weighted sum of mean margins, divided by the gap.

    The same resampled questions are used everywhere, and the gap is recomputed each time."""
    runs = list(margins)
    data = np.column_stack([margins[r] for r in runs])
    if not np.isfinite(data).all():
        raise FloatingPointError("A saved margin is not finite")
    means = data.mean(axis=0)
    draws = resample_weights(len(data), cfg["n_resamples"], cfg["seed"]) @ data

    def combine(term):
        weights = np.array([term.get(r, 0) for r in runs], dtype=float)
        return means @ weights, draws @ weights

    gap, gap_draws = combine({"devanagari": 1, "romanized": -1})
    out = {"n": len(data), "gap": interval(gap, gap_draws),
           "unstable": bool((gap_draws <= 0).mean() > cfg["unstable_share"]), "effects": {}}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, term in terms.items():
            value, samples = combine(term)
            out["effects"][name] = interval(value / gap, samples / gap_draws)
    return out


def accuracy_gap(correct, cfg):
    diff = correct["devanagari"] - correct["romanized"]
    draws = resample_weights(len(diff), cfg["n_resamples"], cfg["seed"]) @ diff
    return interval(diff.mean(), draws)


# ---------- choosing settings (section 7) ----------

def harmless_layers(margins, scan, cfg):
    gap = margins["devanagari"].mean() - margins["romanized"].mean()
    return [layer for layer in scan
            if margins["devanagari"].mean() - margins[f"harm_{layer}"].mean() <= cfg["harmless_max_drop"] * gap]


def choose_settings(margins, scan, pairs, cfg):
    terms = {f"B_{layer}": recovery_term(f"B_{layer}") for layer in scan}
    terms |= {f"late_{s}_{t}": late_term(s, t) for s, t in pairs}
    found = effects(margins, terms, cfg)["effects"]
    recovery = {layer: found[f"B_{layer}"]["value"] for layer in scan}
    late = {(s, t): found[f"late_{s}_{t}"]["value"] for s, t in pairs}
    harmless = harmless_layers(margins, scan, cfg)
    layer = max(harmless, key=lambda x: recovery[x]) if harmless else min(scan)
    source, target = max(pairs, key=lambda p: late[tuple(p)])
    best = max(recovery.values())
    return {"layer": layer, "layer_is_harmless": bool(harmless), "harmless_layers": harmless,
            "source": source, "target": target, "deadline": deadline(recovery, best),
            "tuning_recovery_B": {str(k): v for k, v in recovery.items()},
            "tuning_late_effect": {f"{s}_{t}": v for (s, t), v in late.items()}}


def deadline(recovery, best):
    """Last scanned layer where donor B gives at least half of its best recovery."""
    if best <= 0:
        return None
    return max(layer for layer, value in recovery.items() if value >= best / 2)


# ---------- decision rule (section 7) ----------

LATE = "At least partly late"
LOST = "Consistent with lost"
NOT_IDENTITY = "Word identity at these positions is not the main problem"
INCONCLUSIVE = "Inconclusive"
NOT_SPECIFIC = "Inconclusive: the gain is not specific to the word"


def decide(b, b_minus_wrong, late, c_wrong, cfg):
    b_substantial = b["value"] >= cfg["b_min_recovery"] and b_minus_wrong["low"] > 0
    late_substantial = late["value"] >= cfg["late_min_effect"] and late["low"] > 0
    c_wrong_substantial = c_wrong["value"] >= cfg["late_min_effect"] and c_wrong["low"] > 0
    if b["high"] < cfg["negligible_upper"]:
        return NOT_IDENTITY
    if b_substantial and late_substantial:
        return NOT_SPECIFIC if c_wrong_substantial else LATE
    if b_substantial and late["high"] < cfg["negligible_upper"]:
        return LOST
    return INCONCLUSIVE


def main_test(rows, frozen, cfg):
    """The whole confirmatory analysis of E5."""
    layer, s, t = frozen["layer"], frozen["source"], frozen["target"]
    runs = test_runs(layer, s, t)
    margins, correct, ids = score_table(rows, runs)
    if not ids:
        return None
    b, wrong = f"B_{layer}", f"Bwrong_{layer}"
    terms = {"A": recovery_term(f"A_{layer}"), "B": recovery_term(b), "B wrong word": recovery_term(wrong),
             "C": recovery_term(f"C_{s}_{t}"), "C equal depth": recovery_term(f"C_{t}_{t}"),
             "C wrong word": recovery_term(f"Cwrong_{s}_{t}"),
             "B minus wrong word": {b: 1, wrong: -1}, "Late effect": late_term(s, t)}
    out = effects(margins, terms, cfg)
    e = out["effects"]
    # A share of a gap that may be zero has no meaning, so an unstable gap cannot support a conclusion.
    out["conclusion"] = INCONCLUSIVE if out["unstable"] else decide(e["B"], e["B minus wrong word"], e["Late effect"], e["C wrong word"], cfg)
    out["mean_margin"] = {r: float(margins[r].mean()) for r in runs}
    out["accuracy"] = {r: float(correct[r].mean()) for r in runs}
    out["accuracy_gap"] = accuracy_gap(correct, cfg)
    return out


def test_runs(layer, s, t):
    return ["english", "devanagari", "romanized", f"A_{layer}", f"B_{layer}", f"Bwrong_{layer}",
            f"C_{s}_{t}", f"C_{t}_{t}", f"Cwrong_{s}_{t}", f"D_{s}_{t}", f"D_{t}_{t}"]


test_runs.__test__ = False  # a study function, not a pytest test


# ---------- E6: arrival and damage ----------

def design(words, full):
    """Columns: constant, tokens, log frequency, then (full model) arrival and never arrived."""
    columns = [[1.0, w["tokens"], w["log_frequency"]] +
               ([0.0 if w["arrival"] is None else w["arrival"], float(w["arrival"] is None)] if full else [])
               for w in words]
    return np.array(columns, dtype=float)


def fit(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def arrival_model(tuning, test, cfg):
    """Fit on tuning questions, check once on test questions. Whole questions are resampled."""
    def flat(rows):
        words = [w for r in rows for w in r["words"]]
        groups = np.repeat(np.arange(len(rows)), [len(r["words"]) for r in rows])
        return words, np.array([w["damage"] for w in words]), groups

    words, y, groups = flat(tuning)
    x = design(words, True)
    if len(words) < 10:
        return None
    coefficients = fit(x, y)
    # Per-question sums let every resample be solved without rebuilding the data.
    xx = np.zeros((len(tuning), 5, 5))
    xy = np.zeros((len(tuning), 5))
    np.add.at(xx, groups, x[:, :, None] * x[:, None, :])
    np.add.at(xy, groups, x * y[:, None])
    weights = resample_weights(len(tuning), cfg["n_resamples"], cfg["seed"])
    draws = np.einsum("bij,bj->bi", np.linalg.pinv(np.tensordot(weights, xx, 1), hermitian=True), weights @ xy)
    names = ["constant", "tokens", "log_frequency", "arrival", "never_arrived"]
    out = {"tuning_questions": len(tuning), "tuning_words": len(words),
           "never_arrived_share": float(np.mean([w["arrival"] is None for w in words])),
           "coefficients": {n: interval(c, d) for n, c, d in zip(names, coefficients, draws.T)}}
    test_words, test_y, test_groups = flat(test)
    if not test_words:
        return out
    full_error = (test_y - design(test_words, True) @ coefficients) ** 2
    small_error = (test_y - design(test_words, False) @ fit(design(words, False), y)) ** 2
    counts = np.bincount(test_groups, minlength=len(test))
    gain = np.bincount(test_groups, small_error - full_error, minlength=len(test))
    weights = resample_weights(len(test), cfg["n_resamples"], cfg["seed"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["test_error_drop"] = interval((small_error - full_error).mean(), (weights @ gain) / (weights @ counts))
    out |= {"test_questions": len(test), "test_words": len(test_words),
            "test_error_without_arrival": float(small_error.mean()), "test_error_with_arrival": float(full_error.mean())}
    return out


# ---------- figures ----------

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def _axes(width, height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(figsize=(width, height), dpi=160)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0)
    return figure, axes


def _note(figure, note):
    if note:
        figure.text(0.99, 1.0, note, color=MUTED, fontsize=8, ha="right", va="bottom")


def figure_layers(e3, frozen, path, note=""):
    figure, axes = _axes(8, 4.6)
    scan = e3["scan"]
    for donor, color, label in (("A", BLUE, "A: word in its question"), ("B", ORANGE, "B: word alone")):
        points = [e3["effects"][f"{donor}_{layer}"] for layer in scan]
        axes.fill_between(scan, [p["low"] for p in points], [p["high"] for p in points], color=color, alpha=0.15, lw=0)
        axes.plot(scan, [p["value"] for p in points], color=color, lw=2, marker="o", ms=6, label=label)
    axes.axhline(0, color=MUTED, lw=1)
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    base = axes.get_xaxis_transform()
    if e3["harmless_layers"]:
        axes.plot(e3["harmless_layers"], [0.03] * len(e3["harmless_layers"]), "s", color=INK, ms=6,
                  transform=base, label="Harmless layer")
    if e3["deadline"] is not None:
        axes.axvline(e3["deadline"], color=INK, lw=1.2, ls="--")
        axes.text(e3["deadline"], 1.01, "Deadline", transform=base, ha="center", color=INK, fontsize=9)
    axes.set_xticks(scan)
    axes.set_xlabel("Layer patched (counted from 0)", color=MUTED)
    axes.set_ylabel("Share of the lost margin recovered", color=MUTED)
    axes.set_title(f"Recovery by layer, {e3['n']} tuning questions, 95% intervals", loc="left", color=INK, pad=20)
    axes.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    _note(figure, note)
    figure.savefig(path, bbox_inches="tight", facecolor="white")


def figure_main(main, path, note=""):
    figure, axes = _axes(8, 4)
    rows = [("A", "A: Devanagari word in its question", BLUE), ("B", "B: Devanagari word alone", BLUE),
            ("B wrong word", "Control: B, wrong word", MUTED), ("C", "C: romanized word alone, later layer", BLUE),
            ("C equal depth", "Control: C, equal depth", MUTED), ("C wrong word", "Control: C, wrong word", MUTED),
            ("Late effect", "Late effect", ORANGE)]
    for y, (name, label, color) in enumerate(reversed(rows)):
        e = main["effects"][name]
        axes.plot([e["low"], e["high"]], [y, y], color=color, lw=2, solid_capstyle="round")
        axes.plot(e["value"], y, "o", color=color, ms=9, mec="white", mew=1.5)
        axes.text(1.02, y, f"{e['value']:.2f}  [{e['low']:.2f}, {e['high']:.2f}]", va="center", color=INK,
                  fontsize=9, transform=axes.get_yaxis_transform())
    axes.axvline(0, color=MUTED, lw=1)
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.set_yticks(range(len(rows)), [r[1] for r in reversed(rows)], color=INK)
    axes.set_xlabel("Share of the Devanagari–romanized gap (0 = no change, 1 = gap closed)", color=MUTED)
    axes.set_title(f"Main test, {main['n']} test questions, 95% intervals", loc="left", color=INK)
    _note(figure, note)
    figure.savefig(path, bbox_inches="tight", facecolor="white")


# ---------- report ----------

def show(e, digits=2, scale=1.0, unit=""):
    return f"{e['value'] * scale:.{digits}f}{unit} (95% interval {e['low'] * scale:.{digits}f} to {e['high'] * scale:.{digits}f})"


def spelling_status(path):
    """The author fills the 'ok' column. Until every row is filled, say the check is not done."""
    if not Path(path).exists():
        return "The spellings have not been checked by hand."
    with open(path, encoding="utf-8", newline="") as f:
        marks = [row["ok"].strip().lower() for row in csv.DictReader(f)]
    if not marks or not all(marks):
        return "The spellings have not been checked by hand."
    good = sum(m in ("1", "y", "yes", "ok", "true") for m in marks)
    return f"The author checked {len(marks)} tuning questions by hand and marked {good} of them as acceptable."


def collect(results, frozen_path, cfg):
    """Every number in the report, computed from the saved files."""
    results = Path(results)
    out = {"checks": read_json(results / "checks.json", {}), "run_info": read_json(results / "run_info.json", {}),
           "precision": read_json(results / "precision.json"), "frozen": read_json(frozen_path),
           "spelling_check": spelling_status(results / "spelling_check.csv"),
           "spelling_shares": {s: read_json(results / f"spelling_shares_{s}.json") for s in ("tuning", "test")}}
    tuning = read_lines(results / "scores_tuning.jsonl")
    basic = ["english", "devanagari", "romanized"]
    margins, correct, ids = score_table(tuning, basic)
    if ids:
        out["e1"] = {"n": len(ids), "accuracy": {r: float(correct[r].mean()) for r in basic},
                     "mean_margin": {r: float(margins[r].mean()) for r in basic},
                     "accuracy_gap": accuracy_gap(correct, cfg)}
    scan = out["run_info"].get("scan_layers", [])
    margins, _, ids = score_table(tuning, basic + [f"{k}_{x}" for k in ("A", "B", "harm") for x in scan])
    if scan and len(ids) == cfg["n_tuning"]:
        e3 = effects(margins, {f"{k}_{x}": recovery_term(f"{k}_{x}") for k in "AB" for x in scan}, cfg)
        recovery = {x: e3["effects"][f"B_{x}"]["value"] for x in scan}
        out["e3"] = e3 | {"scan": scan, "harmless_layers": harmless_layers(margins, scan, cfg),
                          "deadline": deadline(recovery, max(recovery.values()))}
    if out["frozen"]:
        test = read_lines(results / "scores_test.jsonl")
        f = out["frozen"]
        done = len(score_table(test, test_runs(f["layer"], f["source"], f["target"]))[2])
        wanted = cfg["n_questions"] - cfg["n_tuning"]
        out["e5_progress"] = [done, wanted]
        if done == wanted:
            out["e5"] = main_test(test, f, cfg)
        parts = [read_lines(results / f"e6_{s}.jsonl") for s in ("tuning", "test")]
        if parts[0] and parts[1]:
            out["e6"] = arrival_model(*parts, cfg)
    return out


def warnings_for(s):
    found = [f"{stage}: {c['warning']}" for stage, c in s["checks"].items() if c.get("warning")]
    found += [f"{stage} STOPPED the study: {c['detail']}" for stage, c in s["checks"].items() if not c["passed"]]
    if s.get("e5", {}).get("unstable"):
        found.append("The gap was zero or negative in more than 1% of resamples, so the test ratios are unstable.")
    if s.get("e3", {}).get("unstable"):
        found.append("The gap was zero or negative in more than 1% of resamples, so the tuning ratios are unstable.")
    if s["frozen"] and not s["frozen"]["layer_is_harmless"]:
        found.append("No scanned layer was harmless, so the earliest scanned layer was used for A and B.")
    if len(s["run_info"].get("code_hashes", [])) > 1:
        found.append("The results were made with more than one version of the code.")
    return found


def result_text(s, figures):
    if "e1" not in s:
        lines = [f"**{NOT_RUN}.** No real result exists."]
        lines += ["", "Conclusion: Not run yet", "", s["spelling_check"]]
        return "\n".join(lines + [""] + [f"- Warning: {w}" for w in warnings_for(s)]).strip()
    percent = lambda x: f"{100 * x:.1f}%"
    lines = []
    if "e5" in s:
        lines += [f"**Conclusion: {s['e5']['conclusion']}**", ""]
    else:
        done, wanted = s.get("e5_progress", [0, "all"])
        lines += [f"**Conclusion: {NOT_RUN}** (the main test has {done} of {wanted} questions)", ""]
    lines += ["### Accuracy", "", "| Questions | Count | English | Devanagari | Romanized | Devanagari − romanized |",
              "|---|---|---|---|---|---|"]
    for name, key in (("Tuning", "e1"), ("Test", "e5")):
        if key in s:
            a = s[key]["accuracy"]
            lines.append(f"| {name} | {s[key]['n']} | {percent(a['english'])} | {percent(a['devanagari'])} | "
                         f"{percent(a['romanized'])} | {show(s[key]['accuracy_gap'], 1, 100, ' points')} |")
    if "e5" in s:
        f = s["frozen"]
        lines += ["", "### Main test", "", f"Layer {f['layer']} for A and B; source layer {f['source']} into target "
                  f"layer {f['target']} for C. Values are shares of the gap in margin, which was "
                  f"{show(s['e5']['gap'])}.", "", "| Measure | Value | 95% interval |", "|---|---|---|"]
        lines += [f"| {n} | {e['value']:.3f} | {e['low']:.3f} to {e['high']:.3f} |" for n, e in s["e5"]["effects"].items()]
    if "e3" in s:
        e3 = s["e3"]
        lines += ["", "### Layers (tuning questions)", "",
                  f"Harmless layers: {', '.join(map(str, e3['harmless_layers'])) or 'none'}. Deadline: "
                  f"{'none' if e3['deadline'] is None else 'layer ' + str(e3['deadline'])}."]
    lines += ["", "### Recognition time and damage (E6)", ""]
    if s.get("e6"):
        e6 = s["e6"]
        c = e6["coefficients"]
        lines.append(f"Fitted on {e6['tuning_words']} words in {e6['tuning_questions']} tuning questions. Change in damage "
                     f"per layer of later arrival: {show(c['arrival'], 4)}. Never arrived: "
                     f"{percent(e6['never_arrived_share'])} of words, coefficient {show(c['never_arrived'], 4)}.")
        if "test_error_drop" in e6:
            better = e6["test_error_drop"]["low"] > 0
            lines.append(f"On {e6['test_words']} words in {e6['test_questions']} test questions, adding arrival lowered the "
                         f"squared error by {show(e6['test_error_drop'], 5)}. Arrival "
                         f"{'improves' if better else 'does not clearly improve'} prediction over length and frequency "
                         "alone. This is an association, not proof of cause.")
    else:
        lines.append(NOT_RUN + ".")
    lines += ["", "### Checks", ""]
    lines += [f"- {k}: {'passed' if c['passed'] else 'FAILED'}. {c['detail']}" for k, c in s["checks"].items()]
    lines += ["", "### Spellings", ""]
    for split, shares in s["spelling_shares"].items():
        if shares:
            lines.append(f"- {split.capitalize()} words: " + ", ".join(f"{k} {percent(v)}" for k, v in shares["shares"].items())
                         + f" ({shares['words']} words).")
    lines.append(f"- {s['spelling_check']}")
    if s["precision"]:
        lines += ["", f"Precision: {s['precision']['precision']}."]
    lines += ["", "### Warnings", ""] + ([f"- {w}" for w in warnings_for(s)] or ["- None."])
    for name, alt in figures:
        lines += ["", f"![{alt}](results/{name})"]
    return "\n".join(lines)


def report(results, frozen_path, cfg, readme=None, note=""):
    """Write summary.json, the figures and report.md. Update the README only for real results."""
    results = Path(results)
    s = collect(results, frozen_path, cfg)
    figures = []
    if "e3" in s:
        figure_layers(s["e3"], s["frozen"], results / "fig_recovery_by_layer.png", note)
        figures.append(("fig_recovery_by_layer.png", "Recovery by layer for donors A and B"))
    if "e5" in s:
        figure_main(s["e5"], results / "fig_main_test.png", note)
        figures.append(("fig_main_test.png", "Main test: recovery for each donor and control, and the late effect"))
    text = result_text(s, figures)
    if "e1" in s:
        write_json(results / "summary.json", s)
        body = (f"{note}\n\n" if note else "") + text.replace("](results/", "](")
        (results / "report.md").write_text(f"# Lost or late? Results\n\n{body}\n", encoding="utf-8")
    if readme and Path(readme).exists():
        page = Path(readme).read_text(encoding="utf-8")
        before, rest = page.split(START)
        Path(readme).write_text(before + START + "\n" + text + "\n" + END + rest.split(END)[1], encoding="utf-8")
    return s, text
