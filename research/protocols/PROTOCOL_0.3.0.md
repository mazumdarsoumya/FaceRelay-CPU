# Experimental protocol

Written 2026-12-29 (committed 15:24 IST) before any held-out identity was processed. Later changes are listed under "Deviations" and never edited in silently.

## Data and partitions

GRID audiovisual corpus (Zenodo 3625687, CC BY 4.0): speakers s1 to s34 except s21, which has no video. For each speaker the clip names are sorted; the first is the reference clip and 20 others are taken at an even stride. RAVDESS (Zenodo 1188976, CC BY-NC-SA 4.0): actors 1 to 24, speech, full-AV files, first file as reference and 5 others at an even stride. The RAVDESS emotion labels are not read or used.

- Fit: GRID s01 to s08 (transform and entropy tables are fitted here).
- Selection: GRID s09 to s12 (all engineering choices are made here).
- Held-out test A: GRID s13 to s34 without s21 (21 identities).
- Held-out test B, cross-corpus: RAVDESS actors 1 to 24.

The reference portrait is frame 0 of the reference clip. It is fixed by rule and never chosen by output quality. If reference preparation rejects frame 0, the next frame at a stride of 5 is tried and the event is logged.

## Primary outcomes

1. Transport-inclusive rate (IPv4 + UDP + application bytes) at matched or lower semantic distortion, new codec against frozen V2.2.
2. Semantic distortion and fraction of concealed frames at 5% independent packet loss, paired by session and seed.

Distortion is measured against the unfiltered MediaPipe state: expression MAE in coefficient units, pose MAE in degrees, and the renderer mesh error (mean vertex displacement divided by inter-ocular distance).

## Secondary outcomes

Rate at other operating points, jitter, reordering, burst loss (Gilbert-Elliott), compound impairment, source-to-output landmark error after rendering, blink and mouth trajectories, conventional codecs, CPU time and memory.

## Controls that must be reported

- A static reference (no motion at all). If the renderer does not beat it, that is stated.
- The trivial fixes to V2.2 (intra refresh every frame; compact header; aggregation) so that the new transform is not credited with what framing alone achieves.
- The cost in added latency of any frame grouping.

## Statistics

The identity is the unit. Clip or session values are averaged within an identity, then compared by paired differences. Confidence intervals: percentile bootstrap over identities, 10,000 resamples, seed 20270131. Tests for the two primary outcomes on the two test sets: Wilcoxon signed-rank, two-sided, Holm correction over the four tests. Everything else is descriptive.

Impairment trials use 20 seeds per condition. Outages that have not ended when a session ends are right-censored and counted.

## Selection rule

On the selection identities, choose the lowest transport-inclusive rate whose clean expression MAE and pose MAE do not exceed those of V2.2, subject to a stated latency budget. After that the configuration is frozen and the held-out sets are run once.

## Deviations

1. (Before held-out processing.) Four GRID source files of development speakers decode to 2 to 5 frames. Clips with fewer than 50 frames are dropped by rule. No held-out clip was affected.
2. (Before held-out processing.) Selection criterion made explicit: added latency budget of 100 ms at 25 fps, which allows blocks of up to 3 frames.
3. (Before held-out processing.) Aligned landmark error (similarity transform on seven stable landmarks) is the main geometric output metric because neither SCL1 nor SCL2 transmits head translation. Unaligned error is still reported.

## Frozen configuration (fixed before any held-out result was computed)

- FaceRelay (FR): block length 3, step index 1 (0.006), dead zone 0.4, no redundancy, model id 0a5ef4db6c85c11e, metric weight 0.5.
- FaceRelay with redundancy (FR+R): as above, previous block repeated 3 step indices coarser; receiver waits one more block.
- Renderer: pose taken relative to the session reference state, jaw gain 2.0; everything else as in V2.2.
- V2.2 comparator: defaults (6/7 bits, intra 30, EMA 0.65, threshold 1, 60 ms playout). Latency-matched comparator: playout 140 ms.
- Receiver playout margin: 60 ms for all. One-way delay is uniform on [0, 2J] for jitter J.

## After the freeze

4. No setting was changed after held-out scoring. The analysis code gained summaries of outcomes already listed above.
5. Reference frames for s22 (frame 15) and a01 (frame 5) follow the fallback rule. The codec's reference state uses the same frames.
6. Reconstruction scored three clips per GRID speaker and two per RAVDESS actor to fit the time available.
7. Landmark time per frame in results/stride.csv was measured under different machine load for each stride and must not be compared.
8. The latency-matched comparator (playout 140 ms) is exact at 25 frames/s; at 29.97 the added block delay is 67 ms.
9. Neural animation baselines, SSIM and human ratings were not run.
10. While checking the final pages, blink counts were found inflated: the analysis had read its own merged file as input. Fixed, with a duplicate check. No mean, interval or test changed.
