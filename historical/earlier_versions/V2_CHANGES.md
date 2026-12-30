# V2 extension map

Author: Soumya Mazumdar · [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar)

SemantiCodec-Lite V2 is software 0.2.0 built by extending the supplied completed 0.1.0 repository. It retains SCL1 format version 1 and all original commands. The new feature is training-free CPU reference-conditioned semantic video reconstruction.

| Area | V2 change |
| --- | --- |
| Codec, quantizers, entropy coder, packets, receiver, perception | Original implementation retained unchanged |
| Existing renderer classes | Original semantic visualization, schematic avatar, and dashboard retained unchanged |
| `renderer/portrait/` | Reference preparation/profile/cache; deterministic mesh topology; semantic controls and bounded 2.5D projection; inverse piecewise texture warping; mouth interior; compositing; causal stabilization; timestamp-aware video output; bounded latest-state worker; profiling and CLI handlers |
| `cli.py` | Registers the separate `portrait` namespace; shared option construction can omit the original renderer selector for the new namespace |
| `experiments/session.py` | Adds an optional generic callback after the existing receiver decoding step; the session itself has no portrait dependency |
| `utils/environment.py` | Adds executed portrait self-test and CPU/training status to doctor |
| Package metadata | Version 0.2.0 and packaged small fictional JPEG fixtures; no additional runtime dependencies |
| Tests | 85 new portrait tests including two optional integration tests, plus an original V1 `.scl` fixture |
| Documentation | V2 architecture, practical commands, fixture provenance, and explicit execution/limitation report |
| Setup/notebooks/CI | Mac next commands, CPU V2 notebook sections, and a video-independent portrait CI demonstration |

The renderer's public `render` method accepts only semantic state and an optional timestamp. Reference texture enters through its prepared profile. The local debug dashboard alone may display sender pixels. This boundary enables `.scl + reference image/profile` rendering with no access to the original source video.

For implementation details see [PORTRAIT.md](PORTRAIT.md). For results actually executed before delivery see [V2_VERIFICATION.md](V2_VERIFICATION.md). [VERIFICATION.md](VERIFICATION.md) remains the separate historical V1 release record.
