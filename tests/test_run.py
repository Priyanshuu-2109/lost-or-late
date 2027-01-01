import json

import pytest
import torch

import run
from src import analysis
from src.data import ROOT, TestSplitLocked, read_json


def new_study(folder, **changes):
    cfg = read_json(ROOT / "config" / "default.json") | run.TINY | changes
    return run.Study(cfg, folder, folder / "frozen.json", tiny=True)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    folder = tmp_path_factory.mktemp("finished")
    assert run.main(["--stage", "all", "--tiny", "--out", str(folder)]) == 0
    return folder


def test_whole_study_on_the_tiny_model(finished):
    summary = read_json(finished / "summary.json")
    assert summary["e5"]["n"] == 24 and all(c["passed"] for c in summary["checks"].values())
    assert summary["e6"]["test_questions"] == 8
    for name in ("report.md", "fig_main_test.png", "fig_recovery_by_layer.png", "spelling_check.csv"):
        assert (finished / name).stat().st_size > 0


def test_an_interrupted_run_resumes_without_duplicates(finished, tmp_path, monkeypatch):
    real_add, calls = run.ResultLog.add, []

    def failing_add(self, row):
        calls.append(row)
        if len(calls) == 200:
            with open(self.path, "a") as f:
                f.write('{"id": "half a li')  # the machine died while writing
            raise KeyboardInterrupt
        real_add(self, row)

    monkeypatch.setattr(run.ResultLog, "add", failing_add)
    with pytest.raises(KeyboardInterrupt):
        run.main(["--stage", "all", "--tiny", "--out", str(tmp_path)])
    monkeypatch.setattr(run.ResultLog, "add", real_add)
    assert run.main(["--stage", "all", "--tiny", "--out", str(tmp_path)]) == 0
    for name in ("scores_tuning.jsonl", "scores_test.jsonl"):
        resumed, straight = (analysis.read_lines(d / name) for d in (tmp_path, finished))
        keys = [(r["id"], r["run"]) for r in resumed]
        assert len(keys) == len(set(keys)) == len(straight)
        wanted = {(r["id"], r["run"]): r["margin"] for r in straight}
        assert all(r["margin"] == pytest.approx(wanted[r["id"], r["run"]], abs=1e-5) for r in resumed)
    ids = [r["id"] for r in analysis.read_lines(tmp_path / "e6_tuning.jsonl")]
    assert len(ids) == len(set(ids)) == 8


def test_test_stages_are_locked_before_the_freeze(tmp_path):
    study = new_study(tmp_path)
    for stage in (study.e5, study.e6, lambda: study.questions("test")):
        with pytest.raises(TestSplitLocked):
            stage()
    assert not (tmp_path / "scores_test.jsonl").exists()


def test_frozen_settings_are_never_overwritten_and_changes_stop_the_study(finished, tmp_path, monkeypatch):
    import shutil
    shutil.copytree(finished, tmp_path / "copy")
    folder = tmp_path / "copy"
    before = (folder / "frozen.json").read_bytes()
    new_study(folder).freeze()
    assert (folder / "frozen.json").read_bytes() == before
    with pytest.raises(run.StudyStopped, match="config"):
        new_study(folder, b_min_recovery=0.01).e5()
    with monkeypatch.context() as m, pytest.raises(run.StudyStopped, match="spelling_picks"):
        m.setattr(run.data, "picks_hash", lambda: "edited")
        new_study(folder).e5()
    with open(folder / "scores_tuning.jsonl", "a") as f:
        f.write("{}\n")
    with pytest.raises(run.StudyStopped, match="tuning scores changed"):
        new_study(folder).e5()


def test_e1_stops_when_the_gap_interval_includes_0(tmp_path):
    study = new_study(tmp_path)
    study.scorer        # load while tiny mode is on
    study.questions("tuning")
    study.tiny = False  # tiny mode only skips this one stop
    with pytest.raises(run.StudyStopped):
        study.e1()
    with pytest.raises(run.StudyStopped):
        study.e2()


def test_self_copy_failure_stops_the_study(tmp_path):
    study = new_study(tmp_path, self_copy_tolerance=-1)
    study.e1()
    with pytest.raises(run.StudyStopped, match="self-copy"):
        study.e2()


def test_made_up_results_never_go_into_results():
    with pytest.raises(SystemExit):
        run.main(["--stage", "e1", "--tiny", "--out", str(ROOT / "results")])
    with pytest.raises(SystemExit):
        run.main(["--stage", "smoke", "--out", str(ROOT / "results")])


def test_time_budget(finished, tmp_path):
    import shutil
    study = new_study(tmp_path / "a", budget_hours=0)
    with pytest.raises(run.OutOfTime):
        study.e1()
    # E6 is the first thing to go, and that is recorded.
    folder = tmp_path / "b"
    shutil.copytree(finished, folder)
    for split in ("tuning", "test"):
        (folder / f"e6_{split}.jsonl").unlink()
    study = new_study(folder)
    study.started -= study.remaining()
    study.e6()
    assert "skipped" in read_json(folder / "checks.json")["e6"]["warning"]


def test_precision_choice(tmp_path):
    record = new_study(tmp_path / "a").choose_precision(4, 4)
    assert record["precision"] == "float32"
    study = new_study(tmp_path / "b", budget_hours=1e-12)
    record = study.choose_precision(4, 0)   # too slow, and the answers agree often enough
    assert record["precision"] == study.scorer.precision == "bfloat16"
    study = new_study(tmp_path / "c", budget_hours=1e-12)
    record = study.choose_precision(4, 5)   # too slow, but the answers do not agree
    assert record["precision"] == study.scorer.precision == "float32"


def test_wrong_words_come_from_another_question(finished):
    study = new_study(finished)
    questions, wrong = study.questions("tuning"), study.wrong("tuning")
    for key in ("deva", "roman"):
        for q in questions:
            here = {w[key] for w in q["words"]}
            for i in range(len(q["words"])):
                word, exact = wrong.pick(q, i, key)
                assert word not in here and (word, exact) == wrong.pick(q, i, key)
                assert exact == (wrong.length[key, word] == wrong.length[key, q["words"][i][key]])


def test_arrival_needs_two_layers_in_a_row():
    layers, eye = 5, torch.eye(4)
    deva = torch.stack([eye[:2]] * layers)                  # two words in the question
    roman = torch.stack([eye[:2].flip(0)] * layers).clone()  # each looks like the other word at first
    roman[1, 0] = eye[0]                                     # word 0: right at layer 1 only, then from layer 3
    roman[3:, 0] = eye[0]
    zero = torch.zeros(layers, 1, 4)
    reference = {"means": {"devanagari": zero, "romanized": zero}, "words": ["c", "a"],
                 "states": torch.stack([eye[[2, 0]]] * layers)}  # the pool's own copy of word a is not a rival
    assert run.arrivals(deva, roman, ["a", "b"], reference) == [3, None]


def test_restore_copies_an_earlier_output(finished, tmp_path):
    import shutil
    earlier = tmp_path / "input" / "some-notebook"
    shutil.copytree(finished, earlier / "results")
    (earlier / "config").mkdir()
    (earlier / "config" / "frozen.json").write_text(json.dumps({"layer": 1}))
    out, frozen = tmp_path / "work" / "results", tmp_path / "work" / "config" / "frozen.json"
    assert run.restore(tmp_path / "input", out, frozen)
    assert (out / "scores_test.jsonl").exists() and read_json(frozen) == {"layer": 1}
    assert run.restore(tmp_path / "input", out, frozen) is None  # never replaces work that exists


def test_depths_for_the_real_model():
    study = run.Study.__new__(run.Study)
    study.cfg = read_json(ROOT / "config" / "default.json")
    study.n_layers = lambda: 34
    assert study.pairs() == [(8, 2), (8, 6), (13, 2), (13, 6), (16, 2), (16, 6)]
    assert study.scan() == [0, 4, 8, 12, 16, 20, 24, 28, 32] and study.e2_layers() == [4, 8, 16]
