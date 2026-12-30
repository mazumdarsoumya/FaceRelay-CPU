# Experimental protocol, overview

The protocols that were committed before testing are kept word for word in `research/protocols/`. This page summarizes them and changes nothing.

| File | Committed | Before |
|---|---|---|
| `PROTOCOL_0.3.0.md` | 2026-12-29 15:24 IST, frozen settings added 15:51 | processing of the 0.3.0 held-out people |
| `PROTOCOL_0.4.0.md` | 2026-12-29 18:40 IST, frozen settings added 19:11 | processing of any CREMA-D frame |
| `PROTOCOL_EXTERNAL_BASELINES.md` | 2026-12-30 00:20 IST | download of the 43 further actors |

The times are those of the private development history. No third party witnessed them. The same system wrote and ran the study, so this is a dated plan and not a registered report.

## People

| Role | People |
|---|---|
| Fit | GRID s01 to s12, RAVDESS a01 to a12 (24) |
| Selection and tuning | GRID s13 to s34 without s21, RAVDESS a13 to a24 (33) |
| Primary evaluation | 48 CREMA-D actors at an even stride through the sorted actor numbers |
| External evaluation | the other 43 CREMA-D actors |

The 45 test people of 0.3.0 had been examined and became development people for 0.4.0. All 91 CREMA-D actors are now examined too. A new unseen test needs another corpus.

Clips follow an even stride through sorted file names. The first file gives the portrait. Clips under 50 frames, or without any detected face, are dropped and counted: 9 of 480 in the primary evaluation.

## Frozen settings

FaceRelay-CPU: G = 3, step index 2, dead zone 0.4, model `fd3b3cc4c2226f6c`. External coders: `results/external_settings.json`. The rule for all motion coders was the lowest network rate subject to limits on expression error, pose error and waiting time. The external comparison added a limit on concealment under loss. Each method had 24 to 56 candidates, all listed in `results/external_tuning.csv`.

## Metrics

Expression MAE in coefficient units and pose MAE in degrees, both against the unfiltered landmark output. Mesh error: mean displacement of the driven mesh in eye distances. Rendered video: landmarks detected again, as a percentage of eye distance, before and after alignment on the stable points. Blinks: a coefficient crossing 0.4, matched within 150 ms per eye and pooled. SSIM on the source face box.

## Channel

Loss state and delay are functions of time, so all coders meet the same channel whenever they send. There are 20 seeds per person and condition. Total delay budgets: 110, 140 and 200 ms in the external evaluation.

## Deviations

They are recorded inside each protocol. One correction came after the external protocol was committed: the LivePortrait subset takes the first motion clip of a person that passes the 50-frame rule, because the script stopped when a person's first clip was shorter. No setting changed.
