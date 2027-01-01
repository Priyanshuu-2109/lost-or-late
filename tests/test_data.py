import json
import re

import pytest

from src import data

LEX = {"भारत": "bharat", "अलग": "alag"}


@pytest.mark.parametrize("text", [
    "भारत की राजधानी क्या है?", "(भारत), “संख्या” 12.5% DNA 20वीं P-मान!", "अलग-अलग मैं/मुझे/मेरा _____ है।",
    "x^2 + y = 3", "पंक्ति एक\n\nपंक्ति  दो", "ई.पू. 500 में ज़्यादा ऑक्सीजन", "५२ और २"])
def test_same_words_same_order(text):
    text = data.normalize(text)
    deva, roman, words = data.romanize_text(text, LEX)
    assert deva == text
    assert len(deva.split()) == len(roman.split())
    assert re.findall(r"\s+", deva) == re.findall(r"\s+", roman)
    for d, r in zip(deva.split(), roman.split()):
        if not data.LETTER.search(d):
            assert d == r
        assert data.EDGES.match(d) is None or not data.LETTER.search(d) or \
            data.EDGES.match(d).group(1, 3) == data.EDGES.match(r).group(1, 3)
    assert not data.LETTER.search(roman)
    for w in words:
        assert deva[slice(*w["deva_span"])] == w["deva"]
        assert roman[slice(*w["roman_span"])] == w["roman"]


def test_words_are_only_devanagari_origin():
    _, roman, words = data.romanize_text("DNA 42 भारत x=2 20वीं", LEX)
    assert [w["deva"] for w in words] == ["भारत", "20वीं"]
    assert roman.startswith("DNA 42 bharat x=2 20")


def test_spelling_choice_and_sources():
    lex = data.best_spellings([("घर", "ghar", "2"), ("घर", "gharr", "2"), ("घर", "gha", "1"), ("वन", "van", "3")])
    assert lex == {"घर": "ghar", "वन": "van"}
    assert data.romanize_run("घर", lex) == ("ghar", "lexicon")
    assert data.romanize_run("है", lex) == ("hai", "table")
    assert data.romanize_run("गणित", lex) == ("ganit", "rule")
    assert data.romanize_word("घर-गणित", lex) == ("ghar-ganit", "rule")


def test_tied_spellings():
    def pick(word, **counts):
        return data.best_spellings([(word, r, n) for r, n in counts.items()])[word]
    assert pick("स्ट्रिप", strept=1, strip=1, stripe=1) == "strip"
    assert pick("संभावना", sambhalana=1, sambhavana=1, sambhavna=1) == "sambhavana"
    assert pick("संभावना", sambhalana=2, sambhavana=1) == "sambhalana"  # more attestations still win
    assert pick("घर", ghara=1, gharb=1) == "ghara"                      # equally close: alphabetical
    assert [data.edit_distance(*p) for p in (("", "ab"), ("abc", "abc"), ("kitten", "sitting"))] == [2, 0, 3]


def write_picks(path, *rows):
    path.write_text("\n".join(["devanagari,tied_spellings,pick", *rows]) + "\n", encoding="utf-8")
    return path


def test_reviewed_picks_decide_ties_only(tmp_path):
    rows = [("वैली", "vaili", 1), ("वैली", "valley", 1), ("घर", "ghar", 2), ("घर", "ghr", 1), ("वन", "van", 1),
            ("वन", "vana", 1)]
    lex = data.best_spellings(rows, data.load_picks(write_picks(tmp_path / "p.csv", "वैली,vaili valley,valley")))
    assert lex == {"वैली": "valley", "घर": "ghar", "वन": "van"}  # no pick for वन, so the rule decides
    for word, pick in (("वैली", "vally"), ("घर", "ghr"), ("शहर", "shahar")):  # a typo, a less attested one, no such word
        with pytest.raises(ValueError, match="spelling_picks.csv"):
            data.best_spellings(rows, {word: pick})
    for bad in (["वैली,x,valley", "वैली,x,vaili"], ["वैली,x,"]):  # listed twice, no pick
        with pytest.raises(ValueError):
            data.load_picks(write_picks(tmp_path / "p.csv", *bad))


def test_the_picks_file_is_complete_and_survives_a_spreadsheet(tmp_path):
    import csv
    with open(data.PICKS, encoding="utf-8-sig", newline="") as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == len(data.load_picks()) == 3970
    for row in saved:
        options = row["tied_spellings"].split()
        assert len(options) > 1 and row["pick"].strip().lower() in options, row
    copy = tmp_path / "copy.csv"
    copy.write_bytes(b"\xef\xbb\xbf" + data.PICKS.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert data.picks_hash(copy) == data.picks_hash()


def test_normalize_replaces_danda():
    assert data.normalize(" है। ") == "है."


def rows():
    made = [{"id": f"q{i}", "answer": 0, "hi": ["भारत है?"] * 5, "en": ["x"] * 5} for i in range(12)]
    made.append({"id": "latin", "answer": 0, "hi": ["x + 1?"] + ["भारत"] * 4, "en": ["x"] * 5})
    return made


CFG = {"seed": 1, "n_questions": 12, "n_tuning": 4}


def test_split_is_fixed_disjoint_and_excludes_latin_only_questions():
    split = data.split_ids(rows(), CFG)
    assert split == data.split_ids(rows()[::-1], CFG)
    assert len(split["tuning"]) == 4 and len(split["test"]) == 8
    assert not set(split["tuning"]) & set(split["test"])
    assert "latin" not in split["tuning"] + split["test"]


def test_test_questions_are_locked_until_frozen(tmp_path):
    frozen = tmp_path / "frozen.json"
    assert len(data.load_questions("tuning", CFG, frozen, (rows(), LEX))) == 4
    with pytest.raises(data.TestSplitLocked):
        data.load_questions("test", CFG, frozen, (rows(), LEX))
    frozen.write_text(json.dumps({}))
    assert len(data.load_questions("test", CFG, frozen, (rows(), LEX))) == 8
