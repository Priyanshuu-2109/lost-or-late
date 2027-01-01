# Decisions made where the specification was silent

All of these were made before any result existed.

## Data

- **Files:** the two Parquet files are downloaded directly at a fixed dataset revision, so the `datasets` library is not
  needed. The three lexicon files are read from the 2 GB Dakshina archive with range requests (about 1.6 MB).
- **Danda:** replaced with a full stop in both versions, so that only the spelling of words differs between them.
- **Zero-width spaces** are removed from all versions.
- **Words with several Devanagari parts**, such as अलग-अलग or मैं/मुझे: each part is romanized separately and the
  punctuation inside is kept. The word counts as one word, and its source is the least certain of its parts.
- **Mixed words**, such as 20वीं or P-मान, count as Devanagari-origin words and are patched. Only their Devanagari
  letters change.
- **Devanagari digits** are numbers, so they stay unchanged.
- **Lexicon spellings** that contain anything but the letters a to z are ignored.
- **Tied lexicon spellings (a departure from the specification):** the specification breaks ties alphabetically. This
  picked errors such as "strept" for स्ट्रिप over the equally attested "strip". An AI model (Claude) reviewed all 3,970
  tied words and picked one of the tied spellings for each: the English spelling for English words, the usual spelling
  for names, and otherwise the way Hindi is commonly typed. The picks are in `config/spelling_picks.csv`.
  - Only tied spellings could be picked, so some picks are merely the best of poor options. Words with a clear most
    attested spelling were not changed, even where it looks wrong.
  - The review covered the whole lexicon, not the words of particular questions. Tuning questions had been seen before
    it; no test question had. The same picks apply to tuning and test questions.
  - Many picks are matters of taste, and no person has checked them all. The author's check of 50 questions is the
    independent test of the spellings.
  - The author approved this before any model result existed. The picks can be edited until the freeze, which locks them.
    An edited pick that is not a tied spelling stops the run.
  - A tied word without a pick would take the spelling with the smallest edit distance to its rule-based
    transliteration, then the first alphabetically. No word needs this now.
- **Common-word table:** used only when the lexicon lacks the word, as specified. The lexicon covers most common words.
- **Rule:** removes only the final inherent vowel, not vowels inside a word. A single-letter word keeps its vowel (न, na).

## Scoring and patching

- **Layers are counted from 0.** A depth of 20% means the layer whose output lies nearest 20% of the way through. For
  34 layers this gives targets 2 and 6, and sources 8, 13 and 16. The scan covers layers 0, 4, ..., 32.
- **Donor states** are kept in the precision of the model body.
- **Batch size is always 1.** Batching was not added.
- **Model revision:** recorded as the Kaggle version, hashes of the config, index and tokenizer files, and the sizes of
  the weight files.
- **Wrong-word control:** the token count is that of the word alone. If no word matches exactly, the nearest count is
  used, and the share of exact matches is saved with each score.
- **E2** uses scanned layers 4, 8 and 16, and donor B for its wrong-word control. Donor C's wrong-word control is in E5.
- **Self-copy tolerance:** a margin change of 0.001.

## Analysis

- **Pilot:** uses target depth 10% with all three sources. The projected width is that of the pair with the highest late
  effect, because the freeze picks its pair the same way.
- **C wrong word "substantial":** a recovery of at least 0.10 with its interval above 0, the same limits as for the late
  effect.
- **Unstable gap in the main test:** the conclusion is "Inconclusive", because a share of a gap that may be zero has no
  meaning.
- **E1 also stops** if romanized text scores clearly higher than Devanagari.
- **E6 model:** ordinary least squares. For words that never arrive, arrival is set to 0 and the indicator absorbs the
  difference. Frequency is the Zipf value from `wordfreq`, a base-10 logarithm. Length is the romanized word's token
  count in the question. Improvement on test questions is the drop in mean squared error against length and frequency
  alone.
- **E6 pool:** 500 different Devanagari words from the 200 tuning questions of E6, one occurrence each. Other copies of
  the target word are not counted as rivals.

## Running

- **Time budget:** 10 of the 660 minutes are kept for the report. If E5 cannot finish, the study stops and says so, and
  no conclusion is printed until all 700 questions are done. E6 is skipped if fewer than 50 questions per split fit.
- **After the freeze**, E5 and E6 refuse to run if the tuning scores, the config, the model or the precision changed.
- **Code version:** each run records a hash of its code. A resumed run with different code gives a warning in the report.
- **Smoke and full runs** are separate private notebooks, so a smoke run never replaces a full run's output.
- **Extra files:** `tests/tiny.py` holds the random-weight model and made-up questions. `run.py` has two extra stages,
  `smoke` and `restore`.
