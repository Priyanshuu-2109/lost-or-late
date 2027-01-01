# Plan for a follow-up study: rewriting, and words in their sentences

**Status: Not run yet. No code has been written for it.** Draft of 31 December 2026, for the author to approve.

This is a separate study. It cannot change the first study's conclusion, which stays "Inconclusive".

## What was already known when this was written

This plan was written **after** seeing all results of the first study, and those results shaped it:

- Putting in the right word, read on its own, helped no more than a wrong word (0.30 and 0.33 of the margin gap).
- The margin can improve while right answers do not. Here, right answers are the main measure.
- On 300 tuning questions, readings taken from inside the full Devanagari question at layer 8 raised right answers from
  31% to 48%. This was not tested on the test questions, and had no wrong-word control.
- The gap was larger on questions the model got right in English: 24.7 points, against 11.7 on all test questions.

So all questions scored here must be new ones.

## The two questions

1. **Rewriting.** If Gemma first rewrites the romanized question in Devanagari, does it then answer better?
2. **Word or sentence.** When a Devanagari reading helps, is the word enough, or must the reading come from the same
   question?

## Questions used

- **Source:** the same Global-MMLU version as before. 13,034 usable questions were not used in the first study. After
  removing repeated texts and texts that match a used question, 12,976 remain.
- **Order:** the 12,976 are shuffled once with seed 2028. The first 2,200 are *candidates*. The next 3,000 are *donors*,
  which only supply sentences and are never scored.
- **Selection:** candidates are scored in English, in order, until 1,000 are right. Those 1,000 are the test questions.
  If fewer than 1,000 are right, all that are right are used.
- **Why English:** choosing by Devanagari or romanized answers would distort the gap being measured.
- **Trial runs** use only the first study's tuning questions.

Spellings, prompts, model, float32 precision and scoring stay as in `docs/method.md`.

## Test 1: rewriting

1. Gemma sees the romanized question with its options, and is asked to rewrite one part of it in Devanagari. This is
   repeated for the question and for each option. It is not asked to answer, and is never shown the correct option.
2. A new, separate prompt holds the five rewritten parts. Gemma answers it exactly like any other question.

The request is fixed: *"Rewrite the following text in Devanagari script. Keep the same words. Do not translate, explain or
answer. Reply with only the rewritten text."* The most likely token is always taken, so there is no randomness.

- Parts with no Devanagari-origin word are copied unchanged.
- An empty rewrite, or one that reaches its length limit (three times the token count of the romanized part, plus 20),
  is replaced by the romanized part. The number of these is reported.
- Everything else is used as written, with no cleaning by hand.

**Measures**

- *Share of the gap closed* = (right answers after rewriting − romanized) / (Devanagari − romanized).
- *Words recovered* = the share of the original Devanagari words that appear in the rewrite, in the same order. Small
  spelling differences (nukta, anusvara and chandrabindu) are ignored.

**Rule.** The first line that fits is the conclusion.

| Result | Conclusion |
|---|---|
| Share closed: interval entirely above 0.50 | Gemma can recover most of what it needs, but does not use it when answering directly |
| Share closed: interval entirely below 0.25, and under 50% of words recovered | Consistent with lost words |
| Share closed: interval entirely below 0.25, and at least 80% of words recovered | The words are recovered, but that does not fix the answers |
| Share closed: interval entirely above 0 | Rewriting helps partly |
| Anything else | Inconclusive |

A success would show that the words are **not lost**. It would not prove that they are recognized **late**.

## Test 2: word or sentence

The state at the last token of each word, at the output of **layer 8**, replaces the matching state in the romanized run.
This is activation patching, an existing technique. Layer 8 is fixed now: it gave the highest recovery for readings from
the full question on the first study's tuning questions.

| Name | Where the Devanagari reading comes from |
|---|---|
| Same question | The same word, in the same question |
| Other sentence | The same word, in a donor question on another subject |
| Wrong word | A different word with the same token count, in a donor question on another subject |

- **Same words in all three.** A word is patched only if all three readings exist for it. In a count on the 2,200
  candidates, 92.7% of words also appear in a donor question on another subject. The token-count condition was not
  counted, so the real share may be lower. It is reported. A question with no such word stays in, unpatched.
- **Choice of donor.** The first suitable occurrence in the shuffled donor list is used. Wrong words are drawn with seed
  2028.
- **Two extra runs, reported but not used to pick a conclusion by themselves:** "same question" with every word patched,
  and "other sentence" placed into the **Devanagari** question. The second shows whether a reading from elsewhere does
  harm even where nothing was wrong.

**Comparisons**, in percentage points of right answers:

- *Total help* = same question − wrong word
- *Word help* = other sentence − wrong word
- *Sentence help* = same question − other sentence

Help is **clear** if it is at least 5 points and its interval is above 0. It is **negligible** if its interval ends below
5 points and it is not clear.

**Rule.** The first line that fits is the conclusion.

| Total help | Word help | Sentence help | Conclusion |
|---|---|---|---|
| Not clear | Any | Any | The earlier clue is not confirmed |
| Clear | Clear | Clear | Both the word and its own sentence matter |
| Clear | Negligible | Clear | The reading must come from its own sentence |
| Clear | Clear | Negligible | The word is enough |
| Anything else | | | Inconclusive |

**Caution built into the rule.** If "other sentence" lowers right answers in the Devanagari question by at least 5 points,
with the interval on the harmful side of 0, any conclusion that the sentence matters gets this added: "This may be damage
from a foreign sentence rather than a missing meaning."

## Intervals and precision

- 95% intervals from 10,000 resamples of whole questions, seed 2028. All versions of a question stay together.
- The gap is recomputed in every resample. If it is zero or negative in more than 1% of them, Test 1 is "Inconclusive".
- **Expected precision:** on right-in-English tuning questions, the difference between two versions had a standard
  deviation of about 0.45 to 0.60. With 1,000 questions, that gives intervals of about ±3 to ±4 points.
- The two tests answer different questions and are reported separately, whatever they show. The margin is also reported,
  but never decides a conclusion.

## Checks that must pass

1. Copying the romanized run's own layer 8 states back changes nothing (limit 0.001).
2. The Devanagari minus romanized gap on the test questions has an interval above 0. Otherwise the study stops.
3. No test or donor question was used in the first study, and no donor question is a test question. The code checks this.
4. On 20 old tuning questions, at least 18 give rewrites with no added comments or answers. If not, the wording of the
   request may be changed **once**, before any new question is scored, and the change is listed below.

## Time

- **Model runs:** about 12,800 (1,770 English runs to find 1,000 right answers, 3,000 donor runs, and 8 runs on each test
  question). At the first study's 0.47 seconds per run, that is about **1.7 GPU hours**.
- **Writing the Devanagari text:** not known yet. The trial will measure it.
- If the projected total is above 11 hours, Test 1 uses only the first 500 test questions. Test 2 keeps all 1,000.

## Order of work

1. The author approves or edits this plan.
2. Write the code and its tests, separate from the first study's code, which stays as it is.
3. With the author's OK, a short trial on Kaggle using old tuning questions.
4. Lock this plan and the settings with a hash.
5. With the author's OK, the full run.

If the result is clear, the same locked plan can be repeated on a second model. That is a later decision.

## Limits

- One language, one model and one set of translated questions.
- Rewriting gives the model extra computation as well as a new script. This test cannot separate the two.
- Rewriting may repair or change a question, so words recovered is reported beside the answers.
- "Same question" readings also carry the topic of the question and the words before them. A gain does not show that the
  meaning of single words is what was missing.
- Only one layer and only the last token of each word are tested.
- Results describe questions that Gemma answers correctly in English, some of them by luck.
- Dwivedi ("Why Do Language Models Miss Hindi and Urdu Facts When the Script Changes?") also moves Devanagari states into
  romanized questions. That work must be cited, and a full search for related work is still to be done. No claim is made
  that these tests are new.

## Changes after approval

None.
