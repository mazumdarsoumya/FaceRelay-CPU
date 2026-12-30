# V2.2 changes from the supplied V2.1

Author: Soumya Mazumdar. [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar).

Software and renderer version: **0.2.2**. SCL magic **SCL1**, binary format **1**, and reference profile format **1** remain unchanged. Preprocessing revision becomes **2**. Existing prepared profiles still load; preparing again is necessary to obtain the new crop and expression baseline.

## Preserved implementation

V2.1 was extracted and tested before edits. The original quantizers, scalar tokens, temporal coder, Huffman coder, packet/container serialization, decoder, network simulator, original avatar, and semantic visualization are retained. There is no image payload added to semantic packets. `ReferenceRenderer.render` still receives only a semantic state and optional timestamp. Source pixels remain in the local sender/debug panel or explicitly requested evaluation code.

## Renderer refinements

- **Reference framing:** automatic face-centered aspect-ratio crop uses detected reference landmarks, generous face margins, and the original image texture. It eliminates the generated top/bottom color padding when sufficient source image area exists. An unsafe crop fails with an actionable `--framing contain` alternative; it does not cut off the face silently. Existing `contain` framing remains selectable.
- **Reference-relative expressions:** preprocessing records the static, validated blendshape coefficients. Deformation is the current expression displacement minus its reference displacement. This is one-image inference, not optimization or training. Untransmitted channels preserve their reference appearance. Old profiles without these coefficients retain the previous neutral assumption. Lip closure is bounded to avoid reversing the inner lip contour.
- **Jaw response:** a fixed jaw group gain of 1.5 increases the deformation range while retaining separate lower-lip, upper-lip, corner, and mandible controls. It is a conservative engineering default motivated by the recording's under-opening and checked for monotonicity/mesh safety; it is not a fitted personal parameter or a demonstrated population-optimal gain.
- **Blink response:** the fixed monotonic curve `1 - (1 - b)^1.6` improves partial-coefficient closure while preserving zero/one endpoints, asymmetry, and immediate blink response. Reference blink compensation accounts for the existing aperture. Squint and eye-wide remain separate controls. The exponent is an explicit ablation parameter.
- **Causal group filtering:** mouth/jaw EMA alpha 0.92 and brow alpha 0.78 replace the uniform 0.72 default for those groups. Mouth velocity allowance becomes 24 coefficient units/s; pose and blink protections retain their own limits. One-Euro mode also uses group-specific fixed settings. No future frame is read. Same-timestamp replay is idempotent for identical input and rejected for conflicting input.
- **Texture computation:** triangle bounds, determinants, and coefficient setup are batched. Bilinear inverse warping still samples immutable reference pixels, with fixed triangle topology. The NumPy mapping is tested against V2.1 within floating-point tolerance. OpenCV remapping remains optional CPU execution.
- **Mouth cavity:** a restrained, reference-colored spatial depth/rim gradient replaces the flatter cavity shading. No true unseen teeth/tongue reconstruction is claimed.

Pose limits and the 2.5D pose transform are deliberately retained. The recording suggests conservative head response, but available evidence does not justify declaring a new pose model or larger default bounds more faithful. The global triangle-area guard can still attenuate several controls when one region becomes unsafe. These remain limitations rather than unmeasured improvement claims.

## Evaluation and reproducibility

`portrait compare` encodes once when necessary, reopens the same SCL for each renderer, and verifies matching decoded-state hashes. The V2.1 renderer/configuration/geometry/warper/compositor/topology are preserved under `semanticodec/evaluation/baseline_v21`; import paths are adapted to isolate the baseline. Both renderers receive the same prepared texture, topology, resolution, sequence, and timestamps. A preparation/layout change is therefore not mislabeled as improved motion in this controlled comparison.

New commands provide shared external-video evaluation, conventional FFmpeg baselines, paired qualitative videos, deterministic loss sweeps, ablations, and randomized unfilled human-study materials. Metrics explicitly distinguish decoded controls, renderer geometry, source/output MediaPipe measurements, and secondary pixel metrics. No evaluator trains anything. No neural evaluation dependencies are installed.

## Actual-user reference policy

Runtime portraits use the image/profile explicitly selected by the user or a one-time local webcam capture confirmed with Space. An invalid/missing required reference fails. Camera commands reject fictional fixtures. There is no stock-image lookup, identity recognition, account database, cross-user default cache, or automatic reference transmission. Reference caching remains opt-in and content-bound; framing/revision changes invalidate the key.

The supplied fictional images remain explicitly labeled regression/demo assets only. They are never a missing-photo fallback. A generic neutral schematic avatar remains a separate original command, not a replacement photographic identity.
