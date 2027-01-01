import numpy as np
import pytest

from src import analysis as an

CFG = {"n_resamples": 2000, "seed": 1, "unstable_share": 0.01, "harmless_max_drop": 0.10, "b_min_recovery": 0.25,
       "late_min_effect": 0.10, "negligible_upper": 0.10}


def e(value, low, high):
    return {"value": value, "low": low, "high": high}


def test_recovery_is_0_without_change_and_1_when_the_gap_is_closed():
    rom = np.random.default_rng(0).normal(0, 1, 100)
    m = {"devanagari": rom + 2, "romanized": rom, "same": rom, "closed": rom + 2, "half": rom + 1}
    out = an.effects(m, {k: an.recovery_term(k) for k in ("same", "closed", "half")}, CFG)
    assert out["gap"]["value"] == pytest.approx(2) and not out["unstable"]
    for name, wanted in (("same", 0), ("closed", 1), ("half", 0.5)):
        assert list(out["effects"][name].values()) == pytest.approx([wanted] * 3)


def test_late_formula():
    n = np.ones(20)
    m = {"devanagari": 10 * n, "romanized": 0 * n, "C_8_2": 5 * n, "C_2_2": 1 * n, "D_8_2": 9 * n, "D_2_2": 8 * n}
    out = an.effects(m, {"late": an.late_term(8, 2)}, CFG)
    assert out["effects"]["late"]["value"] == pytest.approx(((5 - 1) - (9 - 8)) / 10)


def test_unstable_gap_is_flagged_and_never_gives_a_conclusion():
    rng = np.random.default_rng(0)
    m = {"devanagari": rng.normal(0, 1, 50), "romanized": rng.normal(0, 1, 50)}
    assert an.effects(m, {}, CFG)["unstable"]
    frozen = {"layer": 4, "source": 8, "target": 2}
    rows = [{"id": i, "run": r, "margin": rng.normal(), "correct": 1} for i in range(50) for r in an.test_runs(4, 8, 2)]
    assert an.main_test(rows, frozen, CFG)["conclusion"] == an.INCONCLUSIVE


def test_interval_covers_the_true_value():
    rng = np.random.default_rng(3)
    rom = rng.normal(0, 1, 400)
    m = {"devanagari": rom + rng.normal(2, 1, 400), "romanized": rom, "p": rom + rng.normal(1, 1, 400)}
    got = an.effects(m, {"p": an.recovery_term("p")}, CFG)["effects"]["p"]
    assert got["low"] < 0.5 < got["high"] and got["high"] - got["low"] < 0.25


STRONG, NONE, UNSURE = e(0.5, 0.3, 0.7), e(0.01, -0.05, 0.06), e(0.2, -0.1, 0.5)


@pytest.mark.parametrize("b, diff, late, c_wrong, wanted", [
    (STRONG, STRONG, STRONG, NONE, an.LATE),
    (STRONG, STRONG, STRONG, STRONG, an.NOT_SPECIFIC),
    (STRONG, STRONG, NONE, NONE, an.LOST),
    (NONE, NONE, STRONG, NONE, an.NOT_IDENTITY),
    (NONE, NONE, NONE, NONE, an.NOT_IDENTITY),
    (STRONG, STRONG, UNSURE, NONE, an.INCONCLUSIVE),
    (UNSURE, UNSURE, STRONG, NONE, an.INCONCLUSIVE),
    (STRONG, UNSURE, STRONG, NONE, an.INCONCLUSIVE),              # B is not better than a wrong word
    (e(0.2, 0.15, 0.25), STRONG, STRONG, NONE, an.INCONCLUSIVE),  # B is real but too small
    (STRONG, STRONG, e(0.08, 0.02, 0.14), NONE, an.INCONCLUSIVE)])
def test_every_decision(b, diff, late, c_wrong, wanted):
    assert an.decide(b, diff, late, c_wrong, CFG) == wanted


def settings_table(harm):
    n = np.ones(30)
    return {"devanagari": 10 * n, "romanized": 0 * n, "B_0": 2 * n, "B_4": 6 * n, "B_8": 8 * n, "B_12": 3 * n,
            **{f"harm_{k}": v * n for k, v in zip((0, 4, 8, 12), harm)},
            "C_9_2": 4 * n, "C_9_5": 6 * n, "C_2_2": 1 * n, "C_5_5": 1 * n,
            "D_9_2": 9 * n, "D_9_5": 9 * n, "D_2_2": 9 * n, "D_5_5": 9 * n}


def test_choosing_settings():
    scan, pairs = [0, 4, 8, 12], [(9, 2), (9, 5)]
    got = an.choose_settings(settings_table([9.5, 9.0, 8.0, 5.0]), scan, pairs, CFG)
    assert got["harmless_layers"] == [0, 4] and got["layer"] == 4 and got["layer_is_harmless"]
    assert (got["source"], got["target"]) == (9, 5)
    assert got["deadline"] == 8
    got = an.choose_settings(settings_table([1, 1, 1, 1]), scan, pairs, CFG)
    assert got["layer"] == 0 and not got["layer_is_harmless"]


def test_arrival_model_recovers_a_known_effect():
    rng = np.random.default_rng(0)

    def rows(n):
        out = []
        for i in range(n):
            words = []
            for _ in range(8):
                arrival, tokens, frequency = int(rng.integers(0, 30)), int(rng.integers(1, 6)), float(rng.uniform(1, 7))
                arrival = None if rng.random() < 0.2 else arrival
                damage = 0.05 * (arrival or 0) + (2 if arrival is None else 0) + 0.1 * tokens + rng.normal(0, 0.2)
                words.append({"arrival": arrival, "tokens": tokens, "log_frequency": frequency, "damage": damage})
            out.append({"id": i, "words": words})
        return out
    got = an.arrival_model(rows(100), rows(100), CFG)
    assert got["coefficients"]["arrival"]["low"] < 0.05 < got["coefficients"]["arrival"]["high"]
    assert got["coefficients"]["arrival"]["low"] > 0.04
    assert got["test_error_drop"]["low"] > 0


def test_nothing_is_reported_before_a_run(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"top\n{an.START}\nold\n{an.END}\nbottom", encoding="utf-8")
    _, text = an.report(tmp_path / "results", tmp_path / "frozen.json", CFG | {"n_tuning": 3}, readme)
    assert an.NOT_RUN in text and "not been checked by hand" in text
    page = readme.read_text(encoding="utf-8")
    assert page.startswith("top") and page.endswith("bottom") and "old" not in page and an.NOT_RUN in page


def test_spelling_status(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("sample_id,devanagari,romanized,ok\na,x,y,yes\nb,x,y,\n", encoding="utf-8")
    assert "not been checked" in an.spelling_status(path)
    path.write_text("sample_id,devanagari,romanized,ok\na,x,y,yes\nb,x,y,no\n", encoding="utf-8")
    assert "checked 2" in an.spelling_status(path) and "marked 1" in an.spelling_status(path)
