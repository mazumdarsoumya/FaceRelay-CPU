# Literature and novelty

Every reference of the manuscript was matched to Crossref, arXiv, USENIX, NeurIPS or the RFC editor on 2026-12-29. Bibliographic data was checked and some abstracts read. The full texts were not all read; the authors are to read those marked * before submission.

## What is already established

- Sending facial parameters in place of pixels: MPEG-4 facial animation (Tekalp and Ostermann, 2000).
- Transform coding, principal components and interpolation of those parameters: Tao et al., 1999*. Facial action bases: Ahlberg and Li, 1999*.
- Three factors in blendshape compression, namely how many blendshapes are kept, how they are quantized, and how often they are sent with linear interpolation: Trioux et al., ICME 2025*. The public PDF sits behind a bot check that was not bypassed, so only the abstract was read. The half-rate comparator in this work is built from that abstract and is not the authors' implementation.
- Perceptual importance of single blendshapes: Carrigan et al., MIG 2020*. The weight used here is geometric. It is not a perceptual weight.
- Animation coding for lossy Internet streaming: Varakliotis et al., 2001.
- Repeating earlier frames in later packets: RFC 2198, 1997.
- Learned keypoint or feature codecs with neural rendering: Siarohin et al. 2019, Wang et al. 2021, Konuko et al. 2021, Sivaraman et al. (Gemino) 2024, and the review by Chen et al. 2024.
- Semantic conferencing with keypoints and error protection: Jiang et al., 2023.

## Related work by the authors

VineetVC (arXiv:2602.12758) switches a call to audio-driven synthesis when bandwidth drops. It shares the application, not the method, data or results.

## What this work can claim

1. A block code whose distortion weight comes from measured face geometry, with the reference portrait's state as predictor. We found no earlier blendshape codec that does this. The search was limited, so no "first" claim is made. The benefit is 10.1% of the rate at equal mesh error against a scalar coder with the same framing, 4.7% at equal expression error, and nothing measurable in rendered video.
2. An implemented comparator that separates the gain of grouping frames from the gain of the transform.
3. A test on 48 people from a corpus that no design step had seen, and a second one on 43 others against external methods.

## What it cannot claim

New facial parameter coding, new entropy coding, state-of-the-art quality, perceptual gains, photorealism, or superiority to generative renderers. LivePortrait, the one that was run, was more accurate.

## Published figures of related systems

For context only. Conditions differ, so the rows can't be ranked against each other.

| System | Reported rate | Reported speed | Hardware | Read in |
|---|---|---|---|---|
| MPEG-4 facial animation | 0.3 to 2.0 kbps, AT&T implementation | not reported | not reported | Tekalp and Ostermann, 2000, author copy |
| KLT and DCT coding of FAPs | about 20.4 kbps uncoded; roughly two orders of magnitude less at 30 dB, with 16-frame blocks | not reported | not reported | US patent 6,069,631 |
| Trioux et al., 2025 | not in the abstract | not in the abstract | not in the abstract | abstract only |
| LivePortrait, 2024 | not a codec | 12.8 ms per frame | RTX 4090 | abstract |
| Gemino, 2024 | 2.2 to 5 times below conventional codecs at equal perceptual quality | real time at 1024 x 1024 | Titan X GPU | abstract |
| FaceRelay-CPU | 5.12 kbps with headers | 36 frames/s from file to file | one Xeon core | this work |
