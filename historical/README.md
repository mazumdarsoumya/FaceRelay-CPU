# Provenance

FaceRelay-CPU continues an earlier, unpublished codec project by the same maintainer. That codec, version 0.2.2 ("V2.2" in code and tables), is the sequential baseline of the study. Its earlier name appears in this folder, in a few compatibility names in the package, and nowhere in the results.

| Version | Content |
|---|---|
| 0.1.0, 0.2.0, 0.2.1, 0.2.2 | SCL1 codec, network simulator, portrait renderer, evaluation tools |
| 0.3.0 | SCL2 with 34 controls, study on 45 GRID and RAVDESS people |
| 0.4.0 | SCL2 with 37 controls, two CREMA-D evaluations |

| Path | Content |
|---|---|
| `RESEARCH_AUDIT.md` | errors found in the earlier versions and in 0.3.0, and what was done |
| `earlier_versions/` | change logs, metric definitions, notebooks and verification records of 0.1.0 to 0.2.2, as they were. Paths and test counts in them refer to those versions. Two documents that discuss a different, unpublished manuscript were left out. |
| `ARCHIVE_HASHES.txt` | SHA-256 of the four source archives |

## Commits of the private development history

| Commit | Time (IST) | Event |
|---|---|---|
| 7d1b65c | 2026-12-29 15:23 | source of 0.2.2, unmodified |
| 9e923de | 15:24 | protocol of 0.3.0, before held-out processing |
| 4819a15 | 15:51 | codec and renderer of 0.3.0 frozen |
| 31f7d77 | 17:54 | last commit of 0.3.0 |
| cd289ab | 18:40 | protocol of 0.4.0, before CREMA-D is processed |
| e301ca5 | 19:11 | codec and renderer of 0.4.0 frozen |
| 8123b85 | 19:20 | test exclusions recorded before scoring |
| 40e42be | 2026-12-30 00:20 | external protocol and settings, before the 43 actors are downloaded |

The full history is held by the maintainer. It is not public because it contains manuscript drafts and images of corpus speakers. One frozen file, `research/baselines/trioux_inspired.npz`, was hidden by an ignore rule and is missing from commit 40e42be. It holds the model of the half-rate coder, fitted on development people.
