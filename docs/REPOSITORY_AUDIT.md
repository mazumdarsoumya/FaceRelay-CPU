# Repository audit for the 0.4.0 release

The release tree was assembled by copying permitted files from the complete private project. The project itself was not changed. Date of the audit: 2026-12-30.

## Classification of the original project

| Class | Files | Treatment |
|---|---:|---|
| Generated temporary file | 25 | excluded |
| Manuscript material | 36 | excluded, held privately; expected values copied to `results/expected/` |
| Sensitive or private material: images of corpus speakers | 1 | excluded |
| Sensitive or private material: development history | 1 | excluded, held privately |
| Sensitive or private material: internal reviews and correspondence | 4 | excluded |
| Third-party dependency record | 3 | kept, notices rewritten |
| Essential implementation | 123 | kept; package code unchanged byte for byte |
| Experimental configuration | 10 | kept; protocols moved to `research/protocols/` |
| Historical provenance | 106 | kept, moved under `historical/` or left in place |
| Scientific result | 80 | kept in place |
| Reproduction artifact | 63 | kept; output paths changed |
| Documentation | 13 | kept, revised or replaced |
| Restricted data (recordings, portraits, landmark files, weights) | 0 | none present |

Total: 465 files. Each file matched exactly one class.

Compiled Python caches are counted under generated files.

## File movements

| From | To |
|---|---|
| `EXPERIMENTAL_PROTOCOL.md` | `research/protocols/PROTOCOL_0.3.0.md` |
| `EXPERIMENTAL_PROTOCOL_0.4.md` | `research/protocols/PROTOCOL_0.4.0.md` |
| `EXTERNAL_BASELINE_PROTOCOL.md` | `research/protocols/PROTOCOL_EXTERNAL_BASELINES.md` |
| `docs/ALGORITHM.md` | `docs/CODEC_SPECIFICATION.md`, extended |
| `docs/historical/` | `historical/earlier_versions/` |
| `RESEARCH_AUDIT.md` | `historical/RESEARCH_AUDIT.md` |
| `LITERATURE_REVIEW.md` | `docs/LITERATURE_REVIEW.md`, one paragraph removed |
| number macros of the manuscript | `results/expected/` |

The protocols are byte-identical. File names inside them refer to the old locations.

## Kept where they were

- `results/` stays flat. Scripts, checksums and the claim map use these paths. `results/README.md` groups the files by purpose.
- No `configs/` folder was made. The settings are defaults in the package and `results/external_settings.json`, which the scripts read.
- `research/0.3.0/` is unchanged. These scripts write to a manuscript folder that is not here, so they serve as a record.

## Changes to scripts

| File | Change |
|---|---|
| `research/analyze4.py`, `analyze_external_baselines.py`, `figures4.py` | default output under `outputs/`, protocol link updated |
| `research/fig_qual4.py`, `baselines/figure_reconstruction.py` | images of corpus speakers go to `outputs/private_figures`, which Git ignores |
| `research/run_statistics.sh` | compares with `results/expected/`, also checks the results report, restores it on any exit |
| `scripts/run_demo_mac.sh` | command name in a hint corrected |
| `.github/workflows` | old workflow called a command that does not exist, and lacked OpenCV, which four tests need; replaced by `cpu-ci.yml` |
| `pyproject.toml` | description, contacts, `research` extra, lint exceptions for existing code |

No formula, seed, setting, data file or package module was changed.

## Defects found

1. The CI workflow could not have passed.
2. The value table of the external evaluation in `CLAIM_EVIDENCE_MAP.md` was empty. It now lists 185 values.
3. `.gitignore` hid `*.npz`, so `research/baselines/trioux_inspired.npz` was never committed to the private history. The file is included here.
4. User documents named an old command and old cache folders. Updated.
5. Lint reported six findings of style in existing code. They are listed as exceptions, since the package was to stay unchanged.
6. Three links inside `historical/earlier_versions/` point to files that moved or never shipped. They were left as they were.

## Licensing concerns

See `THIRD_PARTY_NOTICES.md`. Open points: the status of tables fitted partly on RAVDESS (non-commercial, share-alike), the notice for tables computed on CREMA-D (ODbL), ownership of the code where institutions may have a claim, and the copyright status of two synthetic portraits.

## Security

No key, password, token, private key, environment file or recording was found in the release tree. The scanner's findings were file checksums and model identifiers. The private history was scanned in the same way, with the same outcome. It does contain manuscript drafts and images of corpus speakers and must not be pushed to a public repository.

`results/test_logs/tests_facerelay_0.4.0.txt` shows a path of the build machine. It names no person and was left unedited.
