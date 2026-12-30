# Statistical validation

## Unit and intervals

The person is the unit. Clips are averaged within a person first. Intervals are 95% percentile bootstrap intervals over people with 10,000 resamples, seed 20270131. Tests are two-sided Wilcoxon signed-rank tests, with Holm correction inside each evaluation.

## Equal-error comparison

Coders differ in both rate and error at their fixed settings. For each person the competitor's step sweep is interpolated in log rate and log error to FaceRelay-CPU's error. There is no extrapolation. A person outside the sweep is dropped and counted.

## Primary evaluation, 48 people, Holm over three

| Outcome | Difference | 95% interval | Adjusted p |
|---|---:|---|---:|
| Rate against the scalar coder at equal expression error | -4.7% | 3.5 to 5.9 lower | 1.0e-8 |
| Unaligned face error against the 0.3.0 renderer | -13.2 points | 11.2 to 15.4 lower | 2.1e-14 |
| Blink F1 per person against the 0.3.0 renderer (33 people with a closure) | +0.30 | 0.13 to 0.47 | 2.8e-3 |

## External evaluation, 43 people, Holm over five

| Outcome | Difference for FaceRelay-CPU | 95% interval | Adjusted p | People |
|---|---:|---|---:|---:|
| Rate at equal expression error, FAP-inspired | +6.2% | 5.1 to 7.2 | 1.3e-11 | 43 |
| same, PCA | +4.0% | 3.1 to 4.8 | 1.6e-8 | 39, 4 outside the sweep |
| same, Trioux-inspired | +27.2% | 26.0 to 28.4 | 1.1e-12 | 43 |
| Unaligned face error, AV1 at a similar rate | -0.37 points | -0.62 to -0.12 | 0.011 | 22 |
| Mouth-opening correlation, AV1 at a similar rate | +0.19 | 0.15 to 0.24 | 9.5e-7 | 22 |

The first three are unfavourable to FaceRelay-CPU.

Secondary results carry no correction: FaceRelay-CPU needs 5.9% less rate than the FAP-inspired coder and 6.7% less than PCA when every datagram is independent. At equal mesh error it needs 1.0% more than either in chained form. LivePortrait's 300 frames are descriptive and were not tested.

## What was checked

- `research/run_statistics.sh` recomputes every reported number from the archived measurements and stops at the first difference.
- `scripts/check_reported_numbers.py` compares the README with the stored values.
- The simulated receiver equalled the real one in 48 runs of the primary study (`research/verify4.py`) and 216 runs of the external one (`research/baselines/verify.py`). Both need the corpus videos.
- Duplicate rows stop the external analysis.

## Known errors of the past

The 0.3.0 selection compared rounded values and picked a setting 0.6% above its own limit. A first count of blinks in 0.3.0 was inflated by a merged file. Both are documented in `historical/RESEARCH_AUDIT.md`, and later releases compare unrounded values.
