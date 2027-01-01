"""Runs the study: python run.py --stage all|e1|e2|pilot|e3|e4|freeze|e5|e6|report

Extra stages: 'smoke' (a short check on Kaggle) and 'restore' (copy an earlier output to resume from).
--tiny uses a random-weight model and made-up questions, and never writes to results/.
"""
import argparse
import csv
import gc
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src import analysis, data
from src.data import ROOT, read_json, write_json

STAGES = ["e1", "e2", "pilot", "e3", "e4", "freeze", "e5", "e6"]
RESERVE = 600  # seconds kept free for the report and the zip file


class StudyStopped(RuntimeError):
    """An automatic check failed."""


class OutOfTime(RuntimeError):
    """The time budget ran out. Finished work is saved."""


def plain_depth(fraction, n_layers):
    """Layer whose output lies nearest the given fraction of depth. Layers count from 0; halves round up."""
    return max(0, int(fraction * n_layers + 0.5) - 1)


# ---------- donors ----------

class AloneStates:
    """States of single words in the fixed prompt, cached on the CPU for the needed layers only."""

    def __init__(self, scorer, layers):
        self.scorer, self.layers, self.states = scorer, sorted(set(layers)), {}
        self.runs, self.seconds = 0, 0.0

    def get(self, word, layer):
        from src.patch import save_states
        from src.score import alone_prompt
        if word not in self.states:
            start = time.time()
            prompt = alone_prompt(self.scorer.tokenizer, word)
            with save_states(self.scorer.layers, self.layers, prompt["positions"]) as saved:
                self.scorer.hidden(prompt["ids"], timed=False)
            self.states[word] = saved
            self.runs, self.seconds = self.runs + 1, self.seconds + time.time() - start
        return self.states[word][layer][0]


class WrongWords:
    """Picks a different word from another question of the same split, matched on token count."""

    def __init__(self, questions, tokenizer, seed):
        from src.score import alone_prompt
        self.seed, self.by_length, self.length = seed, {}, {}
        for key in ("deva", "roman"):
            groups = {}
            for word in sorted({w[key] for q in questions for w in q["words"]}):
                n = alone_prompt(tokenizer, word)["lengths"][0]
                self.length[key, word] = n
                groups.setdefault(n, []).append(word)
            self.by_length[key] = groups

    def pick(self, question, index, key):
        """Returns the word and whether its token count matches exactly."""
        here = {w[key] for w in question["words"]}  # so the donor always comes from another question
        wanted = self.length[key, question["words"][index][key]]
        rng = random.Random(f"{self.seed}|{question['id']}|{index}|{key}")
        for n in sorted(self.by_length[key], key=lambda n: (abs(n - wanted), n)):
            options = [w for w in self.by_length[key][n] if w not in here]
            if options:
                return rng.choice(options), n == wanted
        raise RuntimeError("No word from another question is available as a control")


# ---------- the study ----------

class Study:
    def __init__(self, cfg, out, frozen_path, tiny=False, started=None):
        self.cfg, self.out, self.frozen_path, self.tiny = cfg, Path(out), Path(frozen_path), tiny
        if tiny and self.out.resolve() == (ROOT / "results").resolve():
            raise SystemExit("Made-up results must never go into results/")
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = started or time.time()
        self._scorer, self._source, self._questions = None, None, {}
        self._alone, self._wrong, self._logs = None, {}, {}

    # --- time ---
    def remaining(self):
        return self.cfg["budget_hours"] * 3600 - (time.time() - self.started) - RESERVE

    def check_time(self):
        if self.remaining() <= 0:
            raise OutOfTime("The time budget is used up. Finished work is saved; resume with this output attached.")

    def seconds_per_run(self):
        scorer = self.scorer  # loading it also writes precision.json
        if scorer.runs >= 100:
            return scorer.seconds / scorer.runs
        return read_json(self.out / "precision.json")["seconds_per_run"]

    def announce(self, stage, runs):
        seconds = self.seconds_per_run()
        print(f"[{stage}] {runs} runs to do at {seconds:.3f} s per run: about {runs * seconds / 60:.1f} minutes. "
              f"Budget left: {self.remaining() / 3600:.2f} hours.", flush=True)

    # --- data ---
    def questions(self, split):
        if split == "test":
            self.verify_frozen()
        if split not in self._questions:
            if self.tiny:
                from tests.tiny import LEXICON, made_up_rows
                self._source = (made_up_rows(self.cfg["n_questions"] + 5), LEXICON)
            elif self._source is None and (split == "tuning" or self.frozen_path.exists()):
                self._source = (data.load_raw(self.cfg), data.load_lexicon(self.cfg))
            questions = data.load_questions(split, self.cfg, self.frozen_path, self._source)
            self._questions[split] = questions
            self.save_spellings(split, questions)
        return self._questions[split]

    def save_spellings(self, split, questions):
        words = Counter((w["deva"], w["roman"], w["source"]) for q in questions for w in q["words"])
        with open(self.out / f"spellings_{split}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["devanagari", "romanized", "source", "count"])
            writer.writerows([*key, n] for key, n in sorted(words.items()))
        total = sum(words.values())
        shares = {s: sum(n for k, n in words.items() if k[2] == s) / total for s in ("lexicon", "table", "rule")}
        write_json(self.out / f"spelling_shares_{split}.json", {"words": total, "shares": shares})
        check = self.out / "spelling_check.csv"
        if split == "tuning" and not check.exists():  # never overwrite the author's marks
            with open(check, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_id", "devanagari", "romanized", "ok"])
                for q in questions[:50]:
                    writer.writerow([q["id"], "\n".join(q["devanagari"]), "\n".join(q["romanized"]), ""])

    # --- model ---
    @property
    def scorer(self):
        if self._scorer is None:
            saved = read_json(self.out / "precision.json")
            if saved:
                self._scorer = self.load_model(saved["precision"])
            else:
                self.choose_precision(self.cfg["precision_questions"], self.cfg["precision_min_agree"])
            info = read_json(self.out / "run_info.json", {})
            if info.get("revision", self._scorer.revision) != self._scorer.revision:
                raise StudyStopped("The model files differ from those used for the saved results")
            hashes = info.get("code_hashes", [])
            now = data.code_hash()
            info |= {"revision": self._scorer.revision, "n_layers": self.n_layers(), "scan_layers": self.scan(),
                     "code_hashes": hashes + [now] * (now not in hashes), "libraries": library_versions()}
            write_json(self.out / "run_info.json", info)
        return self._scorer

    def load_model(self, precision):
        if self.tiny:
            from tests.tiny import tiny_scorer
            return tiny_scorer(precision=precision)
        from src.score import load_gemma
        return load_gemma(self.cfg, precision)

    def choose_precision(self, n, min_agree):
        """float32, unless the study would not fit the budget and bfloat16 gives the same answers."""
        questions = self.questions("tuning")[:n]
        self._scorer = self.load_model("float32")
        answers, seconds = self.time_questions(questions)
        hours = self.projected_hours(seconds)
        record = {"precision": "float32", "seconds_per_run": seconds, "projected_hours": hours, "questions": n}
        if hours > self.cfg["budget_hours"]:
            self._scorer = None
            free_memory()
            self._scorer = self.load_model("bfloat16")
            other, fast = self.time_questions(questions)
            agree = sum(a == b for a, b in zip(answers, other))
            record |= {"agree": agree, "bfloat16_seconds_per_run": fast}
            if agree >= min_agree:
                record |= {"precision": "bfloat16", "seconds_per_run": fast,
                           "projected_hours": self.projected_hours(fast)}
            else:
                self._scorer = None
                free_memory()
                self._scorer = self.load_model("float32")
        write_json(self.out / "precision.json", record)
        print(f"Precision: {record['precision']}, {record['seconds_per_run']:.3f} s per run, "
              f"projected total {record['projected_hours']:.1f} hours", flush=True)
        return record

    def time_questions(self, questions):
        from src.score import build_prompt
        prompts = [build_prompt(self._scorer.tokenizer, q, "romanized")["ids"] for q in questions]
        self._scorer.score(prompts[0])  # warm-up, not timed
        start = time.time()
        answers = [int(np.argmax(self._scorer.score(p))) for p in prompts]
        return answers, (time.time() - start) / len(prompts)

    def projected_hours(self, seconds):
        """Runs in the whole study. A word alone is a short prompt, counted as a third of a run."""
        cfg, scan, pairs = self.cfg, len(self.scan()), len(self.pairs())
        tuning, test = cfg["n_tuning"], cfg["n_questions"] - cfg["n_tuning"]
        unique = len({w[k] for q in self.questions("tuning") for w in q["words"] for k in ("deva", "roman")})
        runs = tuning * (3 + 3 * scan + 1 + 2 * pairs + 2 * len(cfg["target_depths"])) + cfg["n_small"] * 10
        runs += test * 12 + cfg["e6_questions"] * (2 + 2 * (2 + cfg["e6_words"]))
        runs += unique * (1 + test / tuning) / 3
        return runs * seconds / 3600

    # --- layers ---
    def n_layers(self):
        return len(self._scorer.layers) if self._scorer else len(self.scorer.layers)

    def scan(self):
        return list(range(0, self.n_layers(), self.cfg["scan_step"]))

    def e2_layers(self):
        return sorted({self.scan()[min(i, len(self.scan()) - 1)] for i in self.cfg["e2_scan_positions"]})

    def pairs(self, targets=None):
        n = self.n_layers()
        found = {(plain_depth(s, n), plain_depth(t, n))
                 for t in targets or self.cfg["target_depths"] for s in self.cfg["source_depths"]}
        return sorted((s, t) for s, t in found if s > t)

    # --- running ---
    def alone(self):
        if self._alone is None:
            layers = self.scan() + [x for pair in self.pairs() for x in pair]
            if self.frozen_path.exists():  # after the freeze only the frozen layers are used
                f = read_json(self.frozen_path)
                layers = [f["layer"], f["source"], f["target"]]
            self._alone = AloneStates(self.scorer, layers)
        return self._alone

    def wrong(self, split):
        if split not in self._wrong:
            self._wrong[split] = WrongWords(self.questions(split), self.scorer.tokenizer, self.cfg["seed"])
        return self._wrong[split]

    def score_runs(self, stage, split, questions, names):
        """Score every question under every named run. Saved after each run; finished runs are skipped."""
        log = ResultLog(self.out / f"scores_{split}.jsonl")
        done = {(r["id"], r["run"]) for r in log.rows}
        todo = [(q, [n for n in names if (q["id"], n) not in done]) for q in questions]
        todo = [(q, left) for q, left in todo if left]
        self.announce(stage, sum(len(left) for _, left in todo) + self.donor_runs(todo))
        for i, (question, left) in enumerate(todo):
            self.check_time()
            self.score_question(split, question, left, log)
            if (i + 1) % 25 == 0:
                print(f"[{stage}] {i + 1}/{len(todo)} questions", flush=True)

    def donor_runs(self, todo):
        """Extra runs needed to collect donor states. A word alone counts as a third of a run."""
        passes = sum(any(n.startswith(k) for n in left) for _, left in todo for k in ("A_", "self_"))
        alone = set()
        for question, left in todo:
            kinds = {n.split("_")[0] for n in left}
            keys = [k for k, users in (("deva", {"B", "harm", "D"}), ("roman", {"C"})) if kinds & users]
            alone |= {w[k] for w in question["words"] for k in keys}
        return passes + len(alone - set(self._alone.states if self._alone else [])) // 3

    def score_question(self, split, question, names, log):
        """Run names: english, devanagari, romanized, self_L, A_L, B_L, Bwrong_L, harm_L,
        C_s_t, Cwrong_s_t (into the romanized run) and D_s_t (Devanagari word alone, into the Devanagari run)."""
        from src.patch import replace_states, save_states
        from src.score import build_prompt, margin
        import torch
        scorer, words = self.scorer, question["words"]
        prompts, captured = {}, {}

        def prompt(version):
            if version not in prompts:
                prompts[version] = build_prompt(scorer.tokenizer, question, version)
            return prompts[version]

        def in_question(version, layer):
            """States of this question's own words, all needed layers saved in one pass."""
            if version not in captured:
                kind = "A_" if version == "devanagari" else "self_"
                layers = [int(n.split("_")[1]) for n in names if n.startswith(kind)]
                p = prompt(version)
                with save_states(scorer.layers, layers, p["positions"]) as saved:
                    scorer.hidden(p["ids"])
                captured[version] = saved
            return captured[version][layer]

        for name in names:
            kind, *numbers = name.split("_")
            numbers = [int(x) for x in numbers]
            source, target = (numbers[0], numbers[-1]) if numbers else (None, None)
            version = kind if kind in data.VERSIONS else ("devanagari" if kind in ("harm", "D") else "romanized")
            row, hooks = {"id": question["id"], "run": name}, None
            if numbers:
                if kind == "A":
                    states = in_question("devanagari", source)
                elif kind == "self":
                    states = in_question("romanized", source)
                else:
                    key = "roman" if kind in ("C", "Cwrong") else "deva"
                    donors = [w[key] for w in words]
                    if kind.endswith("wrong"):
                        picks = [self.wrong(split).pick(question, i, key) for i in range(len(words))]
                        donors = [w for w, _ in picks]
                        row["length_matched"] = sum(exact for _, exact in picks) / len(picks)
                    states = torch.stack([self.alone().get(w, source) for w in donors])
                hooks = replace_states(scorer.layers, target, prompt(version)["positions"], states)
            scores = scorer.score(prompt(version)["ids"], hooks)
            row |= {"scores": scores.tolist(), "answer": question["answer"],
                    "margin": margin(scores, question["answer"]),
                    "correct": int(np.argmax(scores) == question["answer"])}
            log.add(row)

    # --- checks ---
    def check(self, stage, passed, detail, warning=None):
        checks = read_json(self.out / "checks.json", {})
        checks[stage] = {"passed": bool(passed), "detail": detail, "warning": warning}
        write_json(self.out / "checks.json", checks)
        print(f"[{stage}] {'passed' if passed else 'FAILED'}: {detail}" + (f" WARNING: {warning}" if warning else ""),
              flush=True)
        if not passed:
            raise StudyStopped(f"{stage}: {detail}")

    def require(self, *stages):
        checks = read_json(self.out / "checks.json", {})
        for stage in stages:
            if not checks.get(stage, {}).get("passed"):
                raise StudyStopped(f"Stage {stage} must finish and pass first")

    def table(self, split, runs, questions):
        ids = [q["id"] for q in questions]
        rows = analysis.read_lines(self.out / f"scores_{split}.jsonl")
        margins, correct, found = analysis.score_table(rows, runs, ids)
        if len(found) != len(ids):
            raise StudyStopped(f"Only {len(found)} of {len(ids)} {split} questions have every score")
        return margins, correct

    def verify_frozen(self):
        """After the freeze, the tuning scores, thresholds, model and precision must stay the same."""
        f = read_json(self.frozen_path)
        if f is None:
            raise data.TestSplitLocked(f"Test questions are locked until {self.frozen_path} exists")
        if f["tuning_sha256"] != data.file_hash(self.out / "scores_tuning.jsonl"):
            raise StudyStopped("The tuning scores changed after the settings were frozen")
        if f["config"] != self.cfg:
            raise StudyStopped("config/default.json changed after the settings were frozen")
        if f["spelling_picks_sha256"] != data.picks_hash():
            raise StudyStopped("config/spelling_picks.csv changed after the settings were frozen")
        if f["precision"] != self.scorer.precision or f["revision"] != self.scorer.revision:
            raise StudyStopped("The model or precision differs from the frozen one")
        return f

    # --- stages ---
    def e1(self):
        questions = self.questions("tuning")
        self.score_runs("e1", "tuning", questions, data.VERSIONS)
        _, correct = self.table("tuning", data.VERSIONS, questions)
        gap = analysis.accuracy_gap(correct, self.cfg)
        includes_zero = gap["low"] <= 0 <= gap["high"]
        small = 0 < gap["value"] * 100 < self.cfg["small_gap_points"]
        detail = "Accuracy gap, Devanagari minus romanized: " + analysis.show(gap, 1, 100, " points") + "."
        if gap["high"] < 0:
            detail += " Romanized text scored higher."
        passed = gap["low"] > 0 or self.tiny
        self.check("e1", passed, detail + (" The interval includes 0." if includes_zero else ""),
                   f"The accuracy gap is under {self.cfg['small_gap_points']} points." if small else None)

    def e2(self):
        self.require("e1")
        questions = self.questions("tuning")[:self.cfg["n_small"]]
        layers = self.e2_layers()
        names = [f"{k}_{x}" for x in layers for k in ("self", "B", "Bwrong")]
        self.score_runs("e2", "tuning", questions, names)
        margins, _ = self.table("tuning", ["devanagari", "romanized"] + names, questions)
        change = max(float(np.abs(margins[f"self_{x}"] - margins["romanized"]).max()) for x in layers)
        found = analysis.effects(margins, {n: analysis.recovery_term(n) for n in names if n[0] == "B"}, self.cfg)
        write_json(self.out / "e2.json", found | {"largest_self_copy_change": change, "layers": layers})
        limit = self.cfg["self_copy_tolerance"]
        self.check("e2", change <= limit, f"Largest margin change from self-copy: {change:.2g} (limit {limit}) "
                                          f"at layers {layers}.")

    def pilot(self):
        self.require("e1", "e2")
        questions = self.questions("tuning")[:self.cfg["n_small"]]
        pairs = self.pairs([self.cfg["pilot_target_depth"]])
        names = pair_runs(pairs)
        self.score_runs("pilot", "tuning", questions, names)
        margins, _ = self.table("tuning", ["devanagari", "romanized"] + names, questions)
        found = analysis.effects(margins, {f"{s}_{t}": analysis.late_term(s, t) for s, t in pairs}, self.cfg)
        best = max(found["effects"].values(), key=lambda e: e["value"])
        n_test = self.cfg["n_questions"] - self.cfg["n_tuning"]
        width = (best["high"] - best["low"]) / 2 * (len(questions) / n_test) ** 0.5
        write_json(self.out / "pilot.json", found | {"projected_half_width": width, "test_questions": n_test})
        wide = not width <= self.cfg["underpowered_half_width"]
        self.check("pilot", True, f"Projected interval for the late effect with {n_test} questions: ±{width:.3f}.",
                   "The late result is underpowered." if wide else None)

    def e3(self):
        self.require("e1", "e2", "pilot")
        self.score_runs("e3", "tuning", self.questions("tuning"), scan_runs(self.scan()))
        self.check("e3", True, f"Donors A and B and the harmless check at layers {self.scan()}.")

    def e4(self):
        self.require("e1", "e2", "pilot")
        self.score_runs("e4", "tuning", self.questions("tuning"), pair_runs(self.pairs()))
        self.check("e4", True, f"Donor C and depth controls for (source, target) pairs {self.pairs()}.")

    def freeze(self):
        if self.frozen_path.exists():
            self.verify_frozen()
            print("[freeze] The settings are already frozen and are kept.", flush=True)
            return
        self.require("e1", "e2", "pilot", "e3", "e4")
        if (self.out / "scores_test.jsonl").exists():
            raise StudyStopped("Test scores exist but the frozen settings are missing")
        runs = ["devanagari", "romanized"] + scan_runs(self.scan()) + pair_runs(self.pairs())
        margins, _ = self.table("tuning", runs, self.questions("tuning"))
        settings = analysis.choose_settings(margins, self.scan(), self.pairs(), self.cfg)
        settings |= {"tuning_sha256": data.file_hash(self.out / "scores_tuning.jsonl"), "config": self.cfg,
                     "revision": self.scorer.revision, "precision": self.scorer.precision,
                     "code_hash": data.code_hash(), "spelling_picks_sha256": data.picks_hash(),
                     "time": datetime.now(timezone.utc).isoformat()}
        self.frozen_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.frozen_path, "x", encoding="utf-8") as f:  # "x" refuses to overwrite
            json.dump(settings, f, indent=2, ensure_ascii=False)
        self._alone = None  # drop the states of layers that are no longer needed
        print(f"[freeze] layer {settings['layer']}, source {settings['source']}, target {settings['target']}", flush=True)

    def e5(self):
        f = self.verify_frozen()
        questions = self.questions("test")
        names = analysis.test_runs(f["layer"], f["source"], f["target"])
        self.score_runs("e5", "test", questions, names)
        self.table("test", names, questions)  # stops if anything is missing
        self.check("e5", True, f"All {len(questions)} test questions have all {len(names)} scores.")

    def e6(self):
        f = self.verify_frozen()
        self.require("e5")
        cfg = self.cfg
        splits = {s: self.questions(s)[:cfg["e6_questions"]] for s in ("tuning", "test")}
        logs = {s: ResultLog(self.out / f"e6_{s}.jsonl") for s in splits}
        done = {s: {r["id"] for r in logs[s].rows} for s in splits}
        seconds, per_question = self.seconds_per_run(), 2 + cfg["e6_words"]
        spare = self.remaining() / seconds * 0.9 - 2 * len(splits["tuning"])  # runs left after the reference pass
        fits = int((spare / per_question + sum(map(len, done.values()))) // 2)
        n = min(cfg["e6_questions"], fits)
        if n < cfg["e6_min_questions"]:
            self.check("e6", True, "Skipped to stay inside the time budget.", "E6 was skipped: not enough time.")
            return
        todo = [(s, q) for s in splits for q in splits[s][:n] if q["id"] not in done[s]]
        self.announce("e6", len(todo) * per_question + 2 * len(splits["tuning"]))
        if todo:
            reference = self.arrival_reference(splits["tuning"])
            base = {(r["id"]): r["margin"] for s in splits
                    for r in analysis.read_lines(self.out / f"scores_{s}.jsonl") if r["run"] == "romanized"}
            for split, question in todo:
                self.check_time()
                logs[split].add(self.e6_question(question, f["layer"], base[question["id"]], reference))
        self.check("e6", True, f"{n} tuning and {n} test questions.",
                   f"E6 was reduced from {cfg['e6_questions']} to {n} questions per split to save time."
                   if n < cfg["e6_questions"] else None)

    def question_states(self, question, version):
        """[layers, words, width] for this question's own words."""
        import torch
        from src.patch import save_states
        from src.score import build_prompt
        prompt = build_prompt(self.scorer.tokenizer, question, version)
        with save_states(self.scorer.layers, range(self.n_layers()), prompt["positions"]) as saved:
            self.scorer.hidden(prompt["ids"])
        return torch.stack([saved[i].float() for i in range(self.n_layers())])

    def arrival_reference(self, questions):
        """Each script's mean state per layer, and the fixed pool of Devanagari words, from tuning data only."""
        import torch
        first = {}
        for q in questions:
            for i, w in enumerate(q["words"]):
                first.setdefault(w["deva"], (q["id"], i))
        words = sorted(first)
        pool = random.Random(self.cfg["seed"]).sample(words, min(self.cfg["e6_pool"], len(words)))
        wanted, sums, count, states = {first[w]: w for w in pool}, {}, 0, {}
        for q in questions:
            self.check_time()
            for version in ("devanagari", "romanized"):
                s = self.question_states(q, version)
                sums[version] = sums.get(version, 0) + s.sum(dim=1).double()
                if version == "devanagari":
                    count += s.shape[1]
                    states |= {wanted[q["id"], i]: s[:, i].clone() for i in range(s.shape[1]) if (q["id"], i) in wanted}
        means = {v: (total / count).float()[:, None] for v, total in sums.items()}
        return {"means": means, "words": pool, "states": torch.stack([states[w] for w in pool], dim=1)}

    def e6_question(self, question, layer, base, reference):
        from wordfreq import zipf_frequency
        from src.patch import replace_states
        from src.score import build_prompt, margin
        words = question["words"]
        prompt = build_prompt(self.scorer.tokenizer, question, "romanized")
        arrived = arrivals(self.question_states(question, "devanagari"), self.question_states(question, "romanized"),
                           [w["deva"] for w in words], reference)
        rng = random.Random(f"{self.cfg['seed']}|e6|{question['id']}")
        rows = []
        for i in sorted(rng.sample(range(len(words)), min(self.cfg["e6_words"], len(words)))):
            state = self.alone().get(words[i]["deva"], layer)[None]
            scores = self.scorer.score(prompt["ids"], replace_states(self.scorer.layers, layer,
                                                                     [prompt["positions"][i]], state))
            rows.append({"index": i, "devanagari": words[i]["deva"], "romanized": words[i]["roman"],
                         "damage": margin(scores, question["answer"]) - base, "arrival": arrived[i],
                         "tokens": prompt["lengths"][i], "log_frequency": zipf_frequency(words[i]["deva"], "hi")})
        return {"id": question["id"], "words": rows}

    def smoke(self):
        """A short check on Kaggle: two GPUs, loading, precision, self-copy and time per run."""
        import torch
        self.cfg = self.cfg | {"precision_questions": 5, "precision_min_agree": 5}
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        questions = self.questions("tuning")[:5]
        scorer = self.scorer
        layers, (s, t) = self.e2_layers(), self.pairs()[0]
        names = ["devanagari", "romanized", *(f"self_{x}" for x in layers), f"A_{layers[0]}", f"B_{layers[0]}",
                 f"Bwrong_{layers[0]}", f"C_{s}_{t}", f"D_{s}_{t}"]
        self.score_runs("smoke", "tuning", questions, names)
        margins, _ = self.table("tuning", names, questions)
        change = max(float(np.abs(margins[f"self_{x}"] - margins["romanized"]).max()) for x in layers)
        moved = float(np.abs(margins[f"B_{layers[0]}"] - margins["romanized"]).max())
        alone = self.alone()
        record = {"gpus": gpus, "precision": scorer.precision, "layers": self.n_layers(), "revision": scorer.revision,
                  "largest_self_copy_change": change, "largest_donor_B_change": moved,
                  "seconds_per_run": self.seconds_per_run(), "seconds_per_word_alone": alone.seconds / max(1, alone.runs),
                  "projected_hours": read_json(self.out / "precision.json")["projected_hours"],
                  "peak_gpu_gb": [torch.cuda.max_memory_allocated(i) / 1e9 for i in range(len(gpus))],
                  "libraries": library_versions(), "code_hash": data.code_hash()}
        record["passed"] = change <= self.cfg["self_copy_tolerance"] and moved > 0 and (len(gpus) == 2 or self.tiny)
        write_json(self.out / "smoke.json", record)
        print(json.dumps(record, indent=2), flush=True)
        if not record["passed"]:
            raise StudyStopped("The smoke run failed. See smoke.json.")


def arrivals(deva, roman, words, reference):
    """First layer where the right Devanagari word ranks first for two layers in a row; None if never."""
    import torch
    from torch.nn.functional import normalize
    d = normalize(deva - reference["means"]["devanagari"], dim=-1)
    r = normalize(roman - reference["means"]["romanized"], dim=-1)
    p = normalize(reference["states"] - reference["means"]["devanagari"], dim=-1)
    same_here = torch.tensor([[a == b for b in words] for a in words])
    same_pool = torch.tensor([[a == b for b in reference["words"]] for a in words])
    here = r @ d.transpose(1, 2)                       # [layers, words, words]
    correct = here.diagonal(dim1=1, dim2=2)
    others = torch.cat([here.masked_fill(same_here, -2.0), (r @ p.transpose(1, 2)).masked_fill(same_pool, -2.0)], dim=2)
    first = correct > others.max(dim=2).values         # [layers, words]
    both = first[:-1] & first[1:]
    return [int(both[:, i].nonzero()[0]) if both[:, i].any() else None for i in range(len(words))]


def scan_runs(layers):
    return [f"{k}_{x}" for x in layers for k in ("A", "B", "harm")]


def pair_runs(pairs):
    names = [f"{k}_{s}_{t}" for s, t in pairs for k in ("C", "D")]
    return names + [f"{k}_{t}_{t}" for t in sorted({t for _, t in pairs}) for k in ("C", "D")]


class ResultLog:
    """One JSON line per finished piece of work, written to disk at once."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = analysis.read_lines(path)
        if self.path.exists():  # cut off a half-written last line
            content = self.path.read_bytes()
            if content and not content.endswith(b"\n"):
                self.path.write_bytes(content[:content.rfind(b"\n") + 1])

    def add(self, row):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def free_memory():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def library_versions():
    from importlib.metadata import version
    return {n: version(n) for n in ("torch", "transformers", "numpy", "indic-transliteration", "wordfreq")}


def restore(source, out, frozen_path):
    """Copy the furthest earlier output found under source, unless work already exists here."""
    out, frozen_path = Path(out), Path(frozen_path)
    if (out / "scores_tuning.jsonl").exists() or not Path(source).exists():
        return None
    found = [p.parent for p in Path(source).rglob("scores_tuning.jsonl") if p.parent.name == "results"]
    if not found:
        return None
    best = max(found, key=lambda d: sum(p.stat().st_size for p in d.glob("*.jsonl")))
    shutil.copytree(best, out, dirs_exist_ok=True)
    frozen = best.parent / "config" / "frozen.json"
    if frozen.exists() and not frozen_path.exists():
        frozen_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(frozen, frozen_path)
    print(f"Resuming from {best}", flush=True)
    return best


TINY = {"n_questions": 40, "n_tuning": 16, "n_small": 8, "scan_step": 1, "e6_questions": 8, "e6_min_questions": 2,
        "e6_words": 3, "e6_pool": 15, "n_resamples": 500, "target_depths": [0.34], "pilot_target_depth": 0.34,
        "source_depths": [0.5, 0.67, 0.84], "precision_questions": 4, "precision_min_agree": 4}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["all", *STAGES, "report", "smoke", "restore"])
    parser.add_argument("--out", help="output folder (default: results/, or smoke/ for the smoke stage)")
    parser.add_argument("--tiny", action="store_true", help="random weights and made-up questions, for testing")
    parser.add_argument("--started", type=float, help="when the time budget began (seconds since 1970)")
    parser.add_argument("--restore-from", default="/kaggle/input")
    args = parser.parse_args(argv)
    if args.tiny and not args.out:
        parser.error("--tiny needs --out, a temporary folder")
    cfg = read_json(ROOT / "config" / "default.json") | (TINY if args.tiny else {})
    out = Path(args.out or ROOT / ("smoke" if args.stage == "smoke" else "results"))
    real = out.resolve() == (ROOT / "results").resolve()
    if args.stage == "smoke" and real:
        parser.error("the smoke stage never writes to results/")
    frozen_path = ROOT / "config" / "frozen.json" if real else out / "frozen.json"
    if args.stage == "restore":
        restore(args.restore_from, out, frozen_path)
        return 0
    study = Study(cfg, out, frozen_path, args.tiny, args.started)
    if args.stage == "smoke":
        study.smoke()
        return 0
    code = 0
    try:
        for stage in STAGES if args.stage == "all" else [args.stage]:
            if stage != "report":
                getattr(study, stage)()
    except (StudyStopped, OutOfTime) as problem:
        print(f"\nSTOPPED: {problem}", flush=True)
        code = 2
    if args.stage in ("all", "report"):
        note = "TEST ONLY: random weights and made-up questions" if args.tiny else ""
        _, text = analysis.report(out, frozen_path, cfg, ROOT / "README.md" if real else None, note)
        print("\n" + text, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
