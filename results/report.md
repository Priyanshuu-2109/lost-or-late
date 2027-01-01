# Lost or late? Results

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

![Recovery by layer for donors A and B](fig_recovery_by_layer.png)

![Main test: recovery for each donor and control, and the late effect](fig_main_test.png)
