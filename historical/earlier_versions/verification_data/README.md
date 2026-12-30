# Executed V2.2 verification data

Author: Soumya Mazumdar.

These are deliberately retained **synthetic regression measurements**, not a participant dataset or a source/output face-fidelity benchmark. The 180-frame SCL and manual fictional reference geometry are documented test inputs. No real reference photograph, webcam frame, recording crop, model, or output portrait video is included here. The screen-recording file contributes only aggregate text findings; private images stay out of the release.

`cpu/` is the primary alternating-order CPU profile. `synthetic_comparison/` contains sequential renderer/ablation results, exact motion bytes, and per-frame records; its timings include different run conditions and must not replace the paired profile silently. `robustness/` records the same codec states for both renderers. `conventional_smoke` measures FFmpeg compression of a fictional rendered clip, not a camera video or a fair SCL-vs-video quality comparison. `render_difference_pixel_smoke` compares two fictional renderer outputs; it is not source-reconstruction quality. `recording_aggregate_findings` includes raster/manual proxies with explicit limitations.

CSV files accompanying the plots are in `cpu/cpu_profile_frames.csv`, `synthetic_comparison/frame_metrics.csv`, `synthetic_comparison/metrics.csv`, and `robustness/compound_loss.csv`. JSON records configurations, seeds, hashes, and environments. No human-study or neural-baseline scores were collected.

See [the verification report](../V2_2_VERIFICATION.md) for exact scope, commands, and unavailable integration checks.
