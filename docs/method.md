# Method

## The question

A Hindi question typed in English letters has the same words and facts as the Devanagari original, yet models answer it
worse. The model may never identify the words (**lost**), may identify them only after the layers that needed them have
run (**late**), or may identify them in time and fail for another reason (**unused**).

Three hypotheses are tested, not assumed. **H1, reading:** supplying each Devanagari word's identity, without sentence
context, recovers a substantial part of the lost score. **H2, late:** supplying the model's own later-layer reading of
the romanized word also recovers part of it, with no Devanagari. **H3, timing:** words recognized later cause more
damage, after accounting for length and rarity.

## Model, questions and spellings

The model is the text part of `google/gemma-3-4b-it`. The questions are Global-MMLU's Hindi and English test sets,
matched on `sample_id`. Questions with no Devanagari word in the question text are removed. Then 1,000 are drawn with
seed 2027: 300 for tuning and 700 for the test.

Text is normalized to NFC and dandas become full stops. Each whitespace-separated word is stripped of surrounding
punctuation, romanized, and put back. A word takes its most attested spelling in the Dakshina Hindi lexicon. For the
3,970 of 30,000 words whose top spellings are tied, an AI model (Claude) chose one of the tied spellings; the choices are
in `config/spelling_picks.csv`. If the lexicon lacks the word, a small table of common words is used, and then a rule:
transliterate with `indic-transliteration`, simplify to lowercase ASCII, and drop the final inherent vowel. Numbers,
formulas and Latin-script words stay unchanged and are never patched. Both versions always have the same words in the same order.

## Scoring

Each prompt uses Gemma's chat template: a short English instruction, the question, four labelled options, and a request
for one letter. The scores of A, B, C and D are read at the last position and computed in float32. The **margin** is the
correct option's score minus the best wrong option's score. Accuracy is recorded too.

The model runs in float32 across two GPUs. bfloat16 is used only if float32 would not fit the time budget and both give
the same answer on at least 19 of 20 tuning questions. One precision is used for the whole study. float16 is never used.

## Patching

Activation patching is an existing technique. "State at layer L" is the output of decoder layer L, counted from 0, at
the last token of a word, found with the tokenizer's character offsets on the full prompt. A saved state replaces the
state at the matching word in another run. All Devanagari-origin words are patched together, except in E6.

| Donor | Source | Placed at | Tests |
|---|---|---|---|
| A | Devanagari word in its question, layer L | Romanized run, layer L | Identity plus context |
| B | Devanagari word alone, layer L | Romanized run, layer L | Identity only |
| C | Romanized word alone, later layer s | Romanized run, earlier layer t | The model's own reading, given more depth |

"Alone" means the word in the fixed prompt `शब्द: <word>`, with a start token and no question.

There are five controls. *Self-copy* puts the romanized run's own states back and must change nothing. *Wrong word* uses
donor B or C from a different word in another question of the same split, matched on token count. The *harmless check*
patches donor B into the Devanagari run: a layer is harmless if the mean margin falls by at most 10% of the gap. *Equal
depth* is donor C with s = t. *Depth in Devanagari* patches the Devanagari word alone from s into t, and from t into t,
in the Devanagari run.

## Measures

```
gap       = mean(devanagari) - mean(romanized)
recovery  = (mean(patched) - mean(romanized)) / gap
late      = [ (C_s_to_t - C_t_to_t) - (Dev_s_to_t - Dev_t_to_t) ] / gap
```

All terms are mean margins over the same questions. Intervals use 10,000 resamples of whole questions, recomputing the
gap each time. If the gap is zero or negative in more than 1% of resamples, the ratios are reported as unstable.

## Experiments

- **E1:** English, Devanagari and romanized scores on 300 tuning questions. The study stops if the 95% interval of the
  accuracy gap includes 0. A gap under 10 points gives a warning.
- **E2:** self-copy and wrong-word controls at three layers, on 50 tuning questions.
- **Pilot:** donor C and its depth controls on the same 50, to project the interval width for 700 questions. If it is
  wider than ±0.10, the late result is marked underpowered.
- **E3:** donors A and B and the harmless check at every fourth layer, on 300 tuning questions. The *deadline* is the
  last scanned layer where donor B gives at least half of its best recovery.
- **E4:** donor C and its depth controls for six pairs of layers, on 300 tuning questions.
- **Freeze:** the settings are chosen by the rule below and written once.
- **E5:** the main test on 700 test questions.
- **E6:** one word at a time with donor B, up to 10 random words per question, on 200 tuning and 200 test questions.
  *Damage* is the margin gained by fixing that word. *Arrival* is the first layer where the word's romanized state is
  closest to the right Devanagari word, for two layers in a row, among 500 fixed words and the other words of its
  question. Closeness is cosine similarity after subtracting each script's mean from tuning data. Damage is modelled on
  arrival, never arriving, token count and log frequency; the fit uses tuning questions and is checked once on test
  questions. The result is an association, not proof of cause.

## Choosing settings and the decision rule

Written before any result existed, and applied in code.

- **Layer for A and B:** the harmless layer with the highest donor B recovery on tuning questions. If none is harmless,
  the earliest scanned layer, with a warning.
- **Pair for C:** the pair with the highest late effect on tuning questions.

**B substantial** means a recovery of at least 0.25 and an interval of B minus wrong word above 0. **Late substantial**
means a late effect of at least 0.10 with its interval above 0. **Negligible** means the interval's upper end is below
0.10.

| Donor B | Late effect | Conclusion printed |
|---|---|---|
| Substantial | Substantial | At least partly late |
| Substantial | Negligible | Consistent with lost |
| Negligible | Any | Word identity at these positions is not the main problem |
| Anything else | | Inconclusive |

If C's wrong-word control also gives a substantial gain, the printed conclusion is "Inconclusive: the gain is not
specific to the word" instead of "At least partly late".
