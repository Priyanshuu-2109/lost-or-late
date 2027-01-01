# Lost or late?

Author: Priyanshu Srivastav. A personal research project.

## Question

Models answer a Hindi question worse when it is typed in English letters ("bharat ki rajdhani kya hai?") than in
Devanagari ("भारत की राजधानी क्या है?"). The words are the same; only the spelling differs. Why does the model fail?

- **Lost:** it never works out which word the spelling stands for.
- **Late:** it works out the word, but only after the layers that needed it have run.
- **Unused:** it works out the word in time, and fails for another reason.

## In short

- **The problem is real.** On 700 test questions, Gemma 3 4B gets 46.0% right in Devanagari and 34.3% in romanized Hindi.
- **The cause is still open.** The rule fixed before the test gives "Inconclusive". Giving the model the right Devanagari
  word helped no more than giving it a wrong one.
- **The main measure can mislead.** The patch seems to win back 30% of the gap, but right answers barely moved. It mostly
  made the model less sure of itself.
- **There is one clue to follow up.** On tuning questions, states taken from inside the full Devanagari question brought
  accuracy from 31% up to the Devanagari level. The next study is planned around that, and has not been run.

## Method

The study uses activation patching, an existing technique: a layer's output at one token is replaced with a state saved
from another run, and the change in the answer is measured. The model is Gemma 3 4B. Each multiple-choice question is
scored in Devanagari and in romanized Hindi. The romanized run is then repeated with donor states placed at the last
token of every word:

- **A:** the Devanagari word in its question (identity plus context)
- **B:** the Devanagari word alone (identity only)
- **C:** the romanized word alone, taken from a later layer (the model's own reading, given more depth)

Recovery is the share of the lost margin that a donor brings back. Settings are chosen on 300 tuning questions and
frozen before any of the 700 test questions is scored. Details: [docs/method.md](docs/method.md) and
[docs/decisions.md](docs/decisions.md).

## Results

This section is generated from the files in `results/`.

<!-- results:start -->
**Conclusion: Inconclusive**

### Accuracy

| Questions | Count | English | Devanagari | Romanized | Devanagari − romanized |
|---|---|---|---|---|---|
| Tuning | 300 | 53.7% | 47.3% | 31.0% | 16.3 points (95% interval 10.0 to 22.7) |
| Test | 700 | 56.6% | 46.0% | 34.3% | 11.7 points (95% interval 7.6 to 15.9) |

### Main test

Layer 16 for A and B; source layer 13 into target layer 2 for C. Values are shares of the gap in margin, which was 2.90 (95% interval 1.93 to 3.85).

| Measure | Value | 95% interval |
|---|---|---|
| A | 0.135 | 0.060 to 0.223 |
| B | 0.300 | 0.203 to 0.457 |
| B wrong word | 0.326 | 0.223 to 0.491 |
| C | 0.113 | -0.191 to 0.373 |
| C equal depth | -0.352 | -0.803 to -0.074 |
| C wrong word | 0.003 | -0.361 to 0.278 |
| B minus wrong word | -0.025 | -0.047 to -0.008 |
| Late effect | 0.906 | 0.580 to 1.396 |

### Layers (tuning questions)

Harmless layers: 0, 16, 20, 24, 28, 32. Deadline: layer 16.

### Recognition time and damage (E6)

Fitted on 1984 words in 200 tuning questions. Change in damage per layer of later arrival: -0.0019 (95% interval -0.0046 to 0.0008). Never arrived: 5.0% of words, coefficient -0.0116 (95% interval -0.1529 to 0.1304).
On 1989 words in 200 test questions, adding arrival lowered the squared error by -0.00017 (95% interval -0.00039 to 0.00003). Arrival does not clearly improve prediction over length and frequency alone. This is an association, not proof of cause.

### Checks

- e1: passed. Accuracy gap, Devanagari minus romanized: 16.3 points (95% interval 10.0 to 22.7).
- e2: passed. Largest margin change from self-copy: 0 (limit 0.001) at layers [4, 8, 16].
- pilot: passed. Projected interval for the late effect with 700 questions: ±0.168.
- e3: passed. Donors A and B and the harmless check at layers [0, 4, 8, 12, 16, 20, 24, 28, 32].
- e4: passed. Donor C and depth controls for (source, target) pairs [(8, 2), (8, 6), (13, 2), (13, 6), (16, 2), (16, 6)].
- e5: passed. All 700 test questions have all 11 scores.
- e6: passed. 200 tuning and 200 test questions.

### Spellings

- Tuning words: lexicon 91.8%, table 0.7%, rule 7.4% (22090 words).
- Test words: lexicon 92.0%, table 0.7%, rule 7.3% (58232 words).
- The spellings have not been checked by hand.

Precision: float32.

### Warnings

- pilot: The late result is underpowered.

![Recovery by layer for donors A and B](results/fig_recovery_by_layer.png)

![Main test: recovery for each donor and control, and the late effect](results/fig_main_test.png)
<!-- results:end -->

## Extra analysis (exploratory)

Planned in `docs/extra_analysis_plan.md` before any result existed. It cannot change the main conclusion.

| | All test questions (main test) | Right in English | Wrong in English |
|---|---|---|---|
| Questions | 700 | 396 | 304 |
| Accuracy, english | 56.6% | 100.0% | 0.0% |
| Accuracy, devanagari | 46.0% | 70.2% | 14.5% |
| Accuracy, romanized | 34.3% | 45.5% | 19.7% |
| Accuracy gap (points) | 11.7 (95% interval 7.6 to 15.9) | 24.7 (95% interval 18.7 to 30.6) | -5.3 (95% interval -10.5 to -0.3) |
| Margin gap | 2.90 (95% interval 1.93 to 3.85) | 6.80 (95% interval 5.44 to 8.11) | -2.17 (95% interval -3.30 to -1.05) |
| Gap unstable | no | no | yes |
| A | 0.13 (95% interval 0.06 to 0.22) | 0.12 (95% interval 0.08 to 0.17) | 0.08 (95% interval -0.11 to 0.24) |
| B | 0.30 (95% interval 0.20 to 0.46) | 0.02 (95% interval -0.03 to 0.07) | -0.83 (95% interval -1.90 to -0.46) |
| B wrong word | 0.33 (95% interval 0.22 to 0.49) | 0.04 (95% interval -0.02 to 0.09) | -0.86 (95% interval -1.97 to -0.48) |
| C | 0.11 (95% interval -0.19 to 0.37) | -0.32 (95% interval -0.55 to -0.14) | -1.64 (95% interval -3.99 to -0.83) |
| C equal depth | -0.35 (95% interval -0.80 to -0.07) | -0.39 (95% interval -0.64 to -0.20) | -0.50 (95% interval -1.61 to -0.01) |
| C wrong word | 0.00 (95% interval -0.36 to 0.28) | -0.32 (95% interval -0.56 to -0.13) | -1.30 (95% interval -3.30 to -0.55) |
| B minus wrong word | -0.03 (95% interval -0.05 to -0.01) | -0.01 (95% interval -0.02 to -0.00) | 0.03 (95% interval -0.00 to 0.09) |
| Late effect | 0.91 (95% interval 0.58 to 1.40) | 0.90 (95% interval 0.68 to 1.17) | 0.88 (95% interval 0.31 to 1.85) |
| Output of the decision rule | Inconclusive | Word identity at these positions is not the main problem | Inconclusive |

The groups are defined by English accuracy, so that row is 100% or 0% by construction. Differences between the groups were not tested.

To repeat it: `.venv/bin/python extra_analysis.py`.

## A check made after the results (exploratory)

This was added after seeing the results, so it is weaker evidence than the main test. It asks whether the patches produced
more right answers, or only changed how sure the model was. *Lead* is the top option's score minus the second option's,
right or wrong. The full table is in [results/posthoc_check.md](results/posthoc_check.md).

| Change, 700 test questions | Right answers (points) | Lead |
|---|---|---|
| B, the right word, minus romanized | 1.0 (95% interval -0.6 to 2.6) | -2.00 (95% interval -2.19 to -1.81) |
| B, a wrong word, minus romanized | 0.9 (95% interval -0.6 to 2.4) | -2.17 (95% interval -2.35 to -1.99) |
| C minus romanized | -6.9 (95% interval -11.1 to -2.4) | -3.64 (95% interval -3.99 to -3.30) |

To repeat it: `.venv/bin/python posthoc_check.py`.

## Interpretation

**The gap is real, and larger where the model knows the answer.** Typing the same Hindi question in English letters costs
11.7 points. On questions the model gets right in English, it costs 24.7 points.

**Supplying the right word did not fix it.** Donor B won back 0.30 of the lost margin, which looks like progress until it
is set beside its control: a wrong word won back 0.33. Right answers rose by only 1.0 point, with an interval that
includes zero. What did change is confidence. The model's lead for its top option shrank by about 2 points with either
word. On romanized questions the average margin is negative, so anything that makes the model less sure pulls that
average up. I therefore do not read the 0.30 as evidence that the word was missing.

**This does not show that the words were recognized, either.** The rule placed donor B at layer 16, because word-alone
states at layers 4, 8 and 12 damaged the Devanagari run. By layer 16 it may already be too late for a word to help. The
test could not separate "lost" from "unused".

**The late effect of 0.91 is not a finding.** About half of it (0.47) comes from the romanized runs. The other half
(0.44) comes from the same patch doing more harm to the Devanagari runs it is compared with. The patch also lowered right
answers on romanized questions from 34.3% to 27.4%. A real late effect should have raised them.

**The clue worth following.** On the 300 tuning questions, donor A at layer 8 raised right answers from 31.0% to 48.0%,
about the same as Devanagari itself (47.3%). Donor B at the same layer gave 33.7%. The difference is that donor A's states
come from inside the full question. This suggests that what is missing is the word *as read in its sentence*, and that it
sits at the word positions by the early-middle layers. It is only a clue: it was not run on the test questions, it had no
wrong-word control, and those states may carry more than the words, such as the topic of the question.

**What I would do differently.**

1. Make right answers the main measure, and report the margin beside them.
2. Take each Devanagari word from a *different* sentence as well as from its own. That separates the word from its context.
3. Test the plain fix first: does the model answer better if it rewrites the question in Devanagari before answering?

These are the basis of [docs/followup_plan.md](docs/followup_plan.md), which has not been run.

## Related work

- Dwivedi, [*Why Do Language Models Miss Hindi and Urdu Facts When the Script
  Changes?*](https://github.com/OmuNaman/hindi-urdu-script-facts) (Workshop on Deployable AI at AAAI-27), is the closest.
  It copies the Devanagari state of a question's subject into the romanized question in five models, and recovers 5.3 to
  10.1 points. This study patches every word instead, and adds word-alone, later-layer and wrong-word donors.
- Saji et al., [*RomanLens*](https://aclanthology.org/2025.findings-acl.1354/) (Findings of ACL 2025), use patching to show
  that models encode meaning similarly in native and romanized scripts.

This is not a full literature search, and no claim is made that the tests here are new.

## Limits

- One language and one model.
- Annotator spellings do not cover all typing styles.
- Where annotators' top spellings were tied (3,970 of 30,000 lexicon words), an AI model (Claude) chose among them. Some
  choices are matters of taste.
- The questions are translated, and not all translations were checked by people.
- Only the last token of each word is patched.
- The spellings have not been checked by a person yet, so some of the gap may come from unusual spellings.
- The main measure, the margin, can rise without more right answers.
- A word alone may be recognized at a different layer than in a sentence.
- A failed donor C may mean the wrong layers were chosen, so "lost" is weaker evidence than "late".

## How to run

The study runs on Kaggle with two T4 GPUs. Once, by hand: accept the Gemma licence on
[Kaggle](https://www.kaggle.com/models/google/gemma-3), verify your Kaggle phone number (needed for GPUs and internet),
and sign in to the Kaggle CLI.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python kaggle/launch.py smoke
.venv/bin/python kaggle/launch.py status
.venv/bin/python kaggle/launch.py fetch
.venv/bin/python kaggle/launch.py full
```

`smoke` is a short check. `full` is refused until a smoke run of the same code has passed and been fetched. Each push
asks for confirmation. After `full`, use `status` and `fetch` again. If a run ends early, `launch.py full --resume`
continues from its saved output. You can also upload `notebooks/lost_or_late_kaggle.ipynb` to Kaggle, attach
Gemma 3 (Transformers, `gemma-3-4b-it`), choose GPU T4 x2, turn on internet, and press Run All.

To change a spelling pick, edit the `pick` column of `config/spelling_picks.csv` to another spelling from
`tied_spellings`, then run `python make_notebook.py`. This needs a new smoke run, and is refused once the settings are
frozen.

By hand, after the results are fetched: fill in the `ok` column of `results/spelling_check.csv` (yes or no for each of
the 50 questions), then run `python run.py --stage report`.

## Use of AI

Claude, an AI assistant, helped with the code, the runs, the analysis and the drafting of this write-up. It also chose
among tied spellings, as noted above.

## Model and data

- Model: [Gemma 3 4B instruction-tuned](https://www.kaggle.com/models/google/gemma-3) by Google, under the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- Questions: [Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) by Cohere Labs and contributors,
  Apache 2.0.
- Spellings: the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) by Google Research,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The spellings are adapted: the most attested
  romanization of each word is used, and ties are settled by the picks in `config/spelling_picks.csv`.
- Software: [PyTorch](https://pytorch.org), [Transformers](https://github.com/huggingface/transformers),
  [Accelerate](https://github.com/huggingface/accelerate), [NumPy](https://numpy.org),
  [pandas](https://pandas.pydata.org), [Matplotlib](https://matplotlib.org),
  [indic-transliteration](https://github.com/indic-transliteration/indic_transliteration_py) and
  [wordfreq](https://github.com/rspeer/wordfreq).
