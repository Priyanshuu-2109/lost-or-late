# Plan for an extra analysis: questions answered correctly in English

**Status: Run on 31 December 2026, as planned. Results are in `results/extra_analysis.md`.** This is an exploratory analysis. It is not part of the original specification, and it cannot
change the study's main conclusion.

## When this was written

30 December 2026, about 22:36 IST. The full run (Kaggle notebook `lost-or-late`, version 1) was still in the queue and
`results/` was empty. The only real scores seen were the Devanagari and romanized scores of 5 tuning questions from the
two smoke runs. No English score and no test question had been seen.

The code hash of the full run is `b0fcc625c3e7d06d4c8a8b6fb7de4b65873dd28841cad1233ff94fbfa9d50e53`.

## Why

Many of the questions may be too hard for the model. If it does not know an answer in any version, the question says
little about romanized Hindi and adds noise. This analysis asks whether the results look the same on questions the model
can answer.

Questions are chosen by their **English** score, not their Devanagari score. Devanagari is part of the gap being
measured, so choosing questions the model got right in Devanagari would make the gap look larger by chance alone.

## Which questions

- **Right in English (the group of interest):** test questions where the correct option has the highest score in the
  saved `english` run (`correct` = 1).
- **Wrong in English (for comparison):** all other test questions.

No question is moved between groups or removed for any other reason.

## What is computed

Everything comes from the saved scores of E5, so no new model run is needed. For each group:

1. The number of questions.
2. Accuracy in English, Devanagari and romanized Hindi. English accuracy is 100% or 0% by construction and is not a
   finding.
3. The accuracy gap and the margin gap between Devanagari and romanized Hindi.
4. Recovery for donors A, B and C, all their controls, B minus wrong word, and the late effect.

The definitions, the frozen layer and pair of layers, the 95% intervals (10,000 resamples of whole questions, seed 2027)
and the test for an unstable gap are those of the main test in `docs/method.md`. Nothing is chosen again for these
groups.

## How it will be read

The decision rule of the main test is applied to the right-in-English group, and its output is reported as "exploratory".

- **Same conclusion as the main test:** the finding does not seem to depend on questions the model cannot answer.
- **Different conclusion:** both are reported. The main test's conclusion stands, and the difference is a question for a
  new study.
- **Unstable or inconclusive:** reported as such. The group is smaller than 700 questions, so wider intervals are
  expected.

The two groups are shown side by side. A difference between them is described, not claimed as an effect, because no test
of that difference is planned.

## What will be reported

All of the numbers above for both groups, whatever they show, next to the main result and under the heading "Extra
analysis (exploratory)". Any change to this plan after results exist will be listed at the end of this file with its date
and reason.

If the study stops before the test questions are scored, only items 1 to 3 are computed, on the tuning questions that
have all three scores.

## Limits

- With four options, some answers are right by luck, so the right-in-English group still contains guesses.
- Knowing an answer in English does not mean the model knows it in Hindi. The Hindi translation may also be poor.
- Questions the model gets right in English may differ in subject and length from the rest.
- The group is defined by the model's own answers, so its results describe this model on these questions only.

## Changes after results

None.
