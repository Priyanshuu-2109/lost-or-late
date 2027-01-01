"""Questions, romanization and word alignment."""
import csv
import hashlib
import json
import random
import re
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PICKS = ROOT / "config" / "spelling_picks.csv"
FIELDS = ["question", "option_a", "option_b", "option_c", "option_d"]
VERSIONS = ["english", "devanagari", "romanized"]

DEVA = "\u0900-\u0963\u0971-\u097f\u200c\u200d"      # letters and signs, not digits or danda
RUN = re.compile(f"[{DEVA}]+")
LETTER = re.compile("[\u0904-\u0939\u0950\u0958-\u0961\u0972-\u097f]")
CORE = f"(?:[^\\W_]|[{DEVA}])"
EDGES = re.compile(f"^(.*?)({CORE}(?:.*{CORE})?)(.*)$", re.S)

# Used only for very common words that the lexicon does not contain.
COMMON = {
    "है": "hai", "हैं": "hain", "में": "mein", "नहीं": "nahin", "क्या": "kya", "और": "aur",
    "का": "ka", "की": "ki", "के": "ke", "को": "ko", "से": "se", "पर": "par", "ने": "ne",
    "एक": "ek", "यह": "yeh", "वह": "woh", "ये": "ye", "वे": "ve", "हो": "ho", "था": "tha",
    "थी": "thi", "थे": "the", "कि": "ki", "जो": "jo", "तो": "to", "भी": "bhi", "ही": "hi",
    "या": "ya", "हूँ": "hoon", "मैं": "main", "हम": "hum", "आप": "aap", "कौन": "kaun",
    "कौनसा": "kaunsa", "सा": "sa", "सी": "si", "इस": "is", "उस": "us", "न": "na", "ना": "na",
    "लिए": "liye", "कर": "kar", "गया": "gaya", "किया": "kiya", "होता": "hota", "होती": "hoti",
}

# ITRANS output of indic-transliteration -> plain spelling. Longer keys first.
ITRANS = [
    ("RRi", "ri"), ("RRI", "ri"), ("kSh", "ksh"), ("j~n", "gy"), (".Dh", "dh"), (".D", "d"),
    ("Ch", "chh"), ("Sh", "sh"), (".N", "n"), (".n", "n"), (".a", ""), ("~N", "n"), ("~n", "n"),
]
CONSONANT_END = re.compile("[\u0915-\u0939\u0958-\u095f]\u093c?$")
VOWEL_FIX = str.maketrans({"ऑ": "ओ", "ॉ": "ो", "ऍ": "ए", "ॅ": "े", "ऎ": "ए", "ॆ": "े",
                           "ऒ": "ओ", "ॊ": "ो", "\u200c": None, "\u200d": None})


class TestSplitLocked(RuntimeError):
    """Raised when test questions are requested before the settings are frozen."""
    __test__ = False  # the name starts with "Test", so tell pytest it is not a test


def normalize(text):
    text = unicodedata.normalize("NFC", str(text)).replace("\u200b", "").replace("\ufeff", "")
    return text.replace("।", ".").strip()


# ---------- romanization ----------

def edit_distance(a, b):
    """The fewest single-letter insertions, deletions and replacements that turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y)))
    return row[-1]


def pick_spelling(word, counts):
    """Most attested spelling. Ties: closest to the rule-based spelling, then alphabetical."""
    most = max(counts.values())
    tied = sorted(r for r, n in counts.items() if n == most)
    if len(tied) == 1:
        return tied[0]
    rule = rule_spelling(word)
    return min(tied, key=lambda r: edit_distance(r, rule))  # min keeps the first, so alphabetical


def load_picks(path=PICKS):
    """The reviewed choice for each word whose top spellings are tied: {word: spelling}."""
    picks = {}
    with open(path, encoding="utf-8-sig", newline="") as f:  # utf-8-sig: spreadsheets may add a byte-order mark
        for row in csv.DictReader(f):
            word = unicodedata.normalize("NFC", (row.get("devanagari") or "").strip())
            pick = (row.get("pick") or "").strip().lower()
            if not word or not pick:
                raise ValueError(f"{Path(path).name}: a row lacks a word or a pick: {row}")
            if word in picks:
                raise ValueError(f"{Path(path).name}: {word} is listed twice")
            picks[word] = pick
    return picks


def picks_hash(path=PICKS):
    """Covers the choices only, not the file's line endings or column order."""
    return hashlib.sha256(json.dumps(sorted(load_picks(path).items())).encode()).hexdigest()


def best_spellings(rows, picks=None):
    """rows: (native, roman, attestations). Returns one spelling per word.

    picks: reviewed choices among tied spellings. A tied word without one uses the rule in pick_spelling."""
    counts = {}
    for native, roman, n in rows:
        roman = roman.strip().lower()
        if re.fullmatch("[a-z]+", roman):
            word = unicodedata.normalize("NFC", native.strip())
            counts.setdefault(word, Counter())[roman] += int(n)
    best = {w: pick_spelling(w, c) for w, c in counts.items()}
    for word, pick in (picks or {}).items():
        found = counts.get(word, {})
        tied = sorted(r for r, n in found.items() if n == max(found.values()))
        if pick not in tied:
            raise ValueError(f"{PICKS.name}: '{pick}' is not among the most attested spellings of {word}. "
                             f"Choose one of: {', '.join(tied) or 'none, the word is not in the lexicon'}")
        best[word] = pick
    return best


def rule_spelling(word):
    from indic_transliteration import sanscript
    text = sanscript.transliterate(word.translate(VOWEL_FIX), sanscript.DEVANAGARI, sanscript.ITRANS)
    for old, new in ITRANS:
        text = text.replace(old, new)
    text = re.sub("M(?=[pbm])", "m", text).replace("M", "n")
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub("[^a-z]", "", text)
    if CONSONANT_END.search(word) and len(LETTER.findall(word)) > 1 and text.endswith("a"):
        text = text[:-1]
    if not text:
        raise ValueError(f"No Latin spelling could be made for {word!r}")
    return text


def romanize_run(run, lexicon):
    """One unbroken stretch of Devanagari -> (spelling, source)."""
    plain = run.replace("\u200c", "").replace("\u200d", "")
    for key in (run, plain):
        if key in lexicon:
            return lexicon[key], "lexicon"
    if plain in COMMON:
        return COMMON[plain], "table"
    return rule_spelling(plain), "rule"


def romanize_word(core, lexicon):
    """A word may hold several Devanagari runs, such as अलग-अलग. Everything else is kept."""
    sources = []

    def replace(match):
        if not LETTER.search(match.group()):
            return match.group()
        roman, source = romanize_run(match.group(), lexicon)
        sources.append(source)
        return roman

    text = RUN.sub(replace, core)
    source = next((s for s in ("rule", "table", "lexicon") if s in sources), None)
    return text, source  # the least certain source describes the whole word


def romanize_text(text, lexicon):
    """Return both versions and the character span of every Devanagari-origin word in each."""
    deva, roman, words = "", "", []
    for piece in re.split(r"(\s+)", text):
        match = EDGES.match(piece)
        if match is None or piece.isspace() or not LETTER.search(match.group(2)):
            deva, roman = deva + piece, roman + piece
            continue
        before, core, after = match.groups()
        new, source = romanize_word(core, lexicon)
        d, r = len(deva) + len(before), len(roman) + len(before)
        words.append({"deva": core, "roman": new, "source": source,
                      "deva_span": [d, d + len(core)], "roman_span": [r, r + len(new)]})
        deva, roman = deva + piece, roman + before + new + after
    if len(deva.split()) != len(roman.split()):
        raise ValueError(f"The two versions have different word counts: {text!r}")
    return deva, roman, words


# ---------- downloads ----------

def load_lexicon(cfg):
    """Read only the three Hindi lexicon files out of the 2 GB archive, using range requests."""
    import requests
    url, session = cfg["dakshina_url"], requests.Session()
    wanted = {f"dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.{s}.tsv" for s in ("train", "dev", "test")}

    def fetch(start, size):
        reply = session.get(url, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=120)
        if reply.status_code != 206:
            raise RuntimeError(f"The Dakshina download failed with status {reply.status_code}: {url}")
        return reply.content

    def walk(offset):
        found = {}
        while wanted - set(found):
            header = fetch(offset, 512)
            if not header.strip(b"\0"):
                break
            try:
                info = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
            except tarfile.HeaderError:
                break
            if info.name in wanted:
                found[info.name] = fetch(offset + 512, info.size)
            offset += 512 + (info.size + 511) // 512 * 512
            if found and "/hi/lexicons/" not in info.name:
                break
        return found

    found = walk(cfg["dakshina_hint_offset"])
    if wanted - set(found):
        found = walk(0)
    if wanted - set(found):
        raise RuntimeError(f"Files missing from the Dakshina archive: {sorted(wanted - set(found))}")
    rows = []
    for name, content in found.items():
        for line in content.decode("utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 3 or not parts[2].isdigit():
                raise RuntimeError(f"{name} should have 3 columns (word, romanization, count): {line!r}")
            rows.append(parts)
    return best_spellings(rows, load_picks())


def load_raw(cfg):
    """Hindi and English rows matched on sample_id."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    frames = []
    for lang in ("hi", "en"):
        path = hf_hub_download(cfg["dataset"], f"{lang}/test-00000-of-00001.parquet",
                               repo_type="dataset", revision=cfg["dataset_revision"])
        frame = pd.read_parquet(path)
        missing = {"sample_id", "answer", *FIELDS} - set(frame.columns)
        if missing:
            raise RuntimeError(f"Global-MMLU '{lang}' lacks the columns {sorted(missing)}")
        frames.append(frame.set_index("sample_id"))
    hi, en = frames
    rows = []
    for sample_id in sorted(set(hi.index) & set(en.index)):
        h, e = hi.loc[sample_id], en.loc[sample_id]
        if h["answer"] != e["answer"] or h["answer"] not in "ABCD":
            raise RuntimeError(f"The answers disagree or are invalid for {sample_id}")
        rows.append({"id": sample_id, "answer": "ABCD".index(h["answer"]),
                     "hi": [normalize(h[f]) for f in FIELDS], "en": [normalize(e[f]) for f in FIELDS]})
    return rows


# ---------- split ----------

def split_ids(rows, cfg):
    eligible = sorted(r["id"] for r in rows if LETTER.search(r["hi"][0]))
    if len(eligible) < cfg["n_questions"]:
        raise RuntimeError(f"Only {len(eligible)} usable questions; {cfg['n_questions']} are needed")
    chosen = random.Random(cfg["seed"]).sample(eligible, cfg["n_questions"])
    return {"tuning": chosen[:cfg["n_tuning"]], "test": chosen[cfg["n_tuning"]:]}


def build_question(row, lexicon):
    deva, roman, words = [], [], []
    for i, text in enumerate(row["hi"]):
        d, r, found = romanize_text(text, lexicon)
        deva.append(d)
        roman.append(r)
        words += [{"field": i, **w} for w in found]
    return {"id": row["id"], "answer": row["answer"], "words": words,
            "english": row["en"], "devanagari": deva, "romanized": roman}


def load_questions(split, cfg, frozen_path, source=None):
    """The only way to get questions. Test questions stay locked until the settings are frozen.

    source: optional (rows, lexicon), used for made-up data in the tests."""
    if split not in ("tuning", "test"):
        raise ValueError(split)
    if split == "test" and not Path(frozen_path).exists():
        raise TestSplitLocked(f"Test questions are locked until {frozen_path} exists")
    rows, lexicon = source or (load_raw(cfg), load_lexicon(cfg))
    by_id = {r["id"]: r for r in rows}
    return [build_question(by_id[i], lexicon) for i in split_ids(rows, cfg)[split]]


# ---------- small file helpers ----------

def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files(root=ROOT):
    root = Path(root)
    files = [root / "run.py", root / "requirements.txt", root / "config" / "default.json",
             root / "config" / "spelling_picks.csv"]
    return files + sorted((root / "src").glob("*.py")) + sorted((root / "tests").glob("*.py"))


def code_hash(root=ROOT):
    """One hash for all code, so a full run can be tied to the smoke run that tested it."""
    digest = hashlib.sha256()
    for path in source_files(root):
        text = path.read_text(encoding="utf-8-sig").strip()  # the same text the notebook writes out on Kaggle
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + text.encode() + b"\0")
    return digest.hexdigest()
