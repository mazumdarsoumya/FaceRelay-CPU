# Experimental protocol, release 0.4.0

Committed before any CREMA-D frame was processed. The 0.3.0 protocol and results are kept unchanged.

## Why a second study

The 45 test people of 0.3.0 have been examined, and an external review of 0.3.0 prompted the changes made here. They are now development data. Anything reported as a test result for 0.4.0 comes only from new people.

## Correction to 0.3.0

The 0.3.0 rule required development expression error no higher than V2.2. The chosen setting had 0.004818 against 0.004787, 0.6% above the limit, and was chosen from rounded values. Step 0.004 would have met the rule (0.003578 at 3.58 kbps). The 0.3.0 paper also described the choice as minimizing D + lambda R; no lambda was ever set. It was a constrained minimum-rate choice.

## People

- Fit: GRID s01 to s12 and RAVDESS a01 to a12 (24 people).
- Selection: GRID s13 to s34 without s21 and RAVDESS a13 to a24 (33 people).
- Test: CREMA-D, 48 of 91 actors at an even stride, first file as reference, 10 others at an even stride. Scored once, after the freeze.

CREMA-D is scripted studio speech. It adds new people, a new camera and a wider age range. It is not webcam data, and no claim about webcams will be made.

## Selection rule for the codec

Among block lengths 1, 2, 3, 5 and the fixed step list, take the lowest network rate for which (a) selection-set expression MAE and pose MAE are at or below those of V2.2, compared unrounded, and (b) block delay is at most 100 ms.

## Primary outcomes on the test set

1. Network rate of the proposed code against an implemented comparator with the same three-frame datagrams, same 5-byte framing, same independence and same arithmetic coder, but scalar quantization and frame differences in place of the transform, at matched expression error. The match is made per person by linear interpolation of log rate over the comparator's quantizer sweep.
2. Unaligned face landmark error of rendered video, 0.4.0 against 0.3.0.
3. Blink F1 per eye (threshold 0.4, 150 ms), 0.4.0 against 0.3.0, compared by person among people with at least one source event.

Wilcoxon signed-rank, two-sided, Holm over the three. Intervals: percentile bootstrap over people, 10,000 resamples, seed 20270131.

## Secondary outcomes

Spatial-only and temporal-only transforms; weighted against unweighted metric, judged on re-detected landmarks of rendered video and not on the mesh; a scheme built on the three factors named in the abstract of Trioux et al. (2025) (number of blendshapes, quantization, update frequency with linear interpolation), labelled as our reading of the abstract; AV1 over size and frame rate; loss, jitter and bursts at equal total delay on a shared time trace; a paced two-process run over UDP; CPU time.

## Rules carried over

The person is the unit. Clips under 50 frames are dropped. The reference is frame 0 of the reference clip, or the next accepted at a stride of 5. Coded tails are padded by the encoder and only decoded frames are scored. Detection masks are coded. Unfavourable results are reported.

## Deviations

1. (Before the freeze.) The choice of transform was left open in the plan and was made on the selection people by network rate at equal mesh error, because the metric is meant to serve the rendered face. At a mesh error of 0.0015 eye distances the weighted spatial and temporal transform needs 4.26 kbps, the unweighted one 4.53, a temporal transform alone 4.39 and frame differences 4.70. At equal expression error of 0.006 a temporal transform alone is cheaper: 4.10 against 4.23. Both comparisons will be reported on the test set.
2. (Before the freeze.) Because of point 1, network rate at matched mesh error against the scalar comparator is reported beside primary outcome 1. It is secondary.

## Frozen configuration

- States: 37 controls, the 34 of 0.3.0 plus horizontal and vertical head shift (in eye distances) and log scale, relative to the portrait.
- Code: weighted transform (weight 0.5, both terms scaled by the motion they carry), three-frame blocks, step index 2 (0.009), dead zone 0.4, model id fd3b3cc4c2226f6c. The rule compared unrounded values: expression MAE 0.005698 against a limit of 0.006005, pose MAE 0.0403 against 0.3345. The next coarser step fails.
- Redundant variant: previous block repeated 3 indices coarser.
- Renderer: linear basis of 36 features (ridge penalty 0.03, fitted on 24 people), eyelid gain 1.4, mouth gain 1.3, rigid motion applied to the whole frame.
- Scalar comparator: scalar_diff, unweighted diagonal metric, steps 0 to 5.

## After the freeze

3. (Before scoring.) Eight test clips are shorter than 50 frames and dropped by the standing rule. One further clip has no detected face in any frame, so it has no ground truth; it is dropped and counted here. 471 test clips remain.
