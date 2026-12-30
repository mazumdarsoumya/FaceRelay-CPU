# Claim and evidence map, 0.4.0

Every measured value reported for 0.4.0 is written by a script from the tables in `results/`. This page lists the claims, their evidence and limits, then the values with their sources. `bash research/run_statistics.sh` recomputes them. In the source column, "V2.2" is the sequential baseline (see `research/README.md` for all labels).

## Claims

| Claim | Evidence | Limit |
|---|---|---|
| Grouping frames gives about 98% of the saving over the sequential baseline | implemented scalar coder, `test4_codec` | matched by interpolation over its step sweep |
| The transform removes a further 4.7% at equal expression error | paired by person, `statistics4.json` | about 2% worse than simpler transforms at equal expression error |
| Geometry weighting lowers rate at equal mesh error by 6.2% | `test4_codec` | mesh-level metric, the one it is built for |
| No visible benefit of the weighting in rendered video | `test4_recon`, `klt_dct_a0.5 s6` against `klt_dct_a0 s6` | one coarse step, a landmark detector as judge |
| Head shift and scale cause the drop in unaligned error | `test4_recon`, "no rigid" against the proposed code | landmarks from the same detector |
| A loss stays inside its datagram | `tests/test_block_codec.py`, `test4_net` | the held state still differs from the source |
| Three-frame blocks lose more frames under strong jitter and a short budget | `test4_net`, jitter100 | simulated channel |
| FaceRelay-CPU needs more rate than FAP-inspired, PCA and Trioux-inspired coders at equal expression error | `external_matched.csv`, `external_statistics.json` | inspired coders, not the original systems |
| It needs less when every datagram is independent | `external_matched.csv` | secondary outcome, no correction |
| Lower face error and higher mouth correlation than AV1 at a similar rate | `external_statistics.json` | 22 people, 18 settings; AV1 has higher SSIM |
| LivePortrait is more accurate and far slower on a CPU | `external_liveportrait.csv`, `external_liveportrait_onecore.json` | 6 people, 300 frames, descriptive |
| Paced two-process run without concealed frames at a 60 ms margin | `live4.json` | file input, one machine, no display, no Internet |
| Protocols and settings fixed before scoring | commits cd289ab, e301ca5, 8123b85 and 40e42be of the private history | no third party witnessed it |

## Values of the primary evaluation, 48 people

Written by `research/analyze4.py`. Unrounded values: `results/numbers4.csv`. Expected values: `results/expected/numbers.tex`.

| Name | Value | Source |
|---|---|---|
| NP | 48 | people |
| OldPay | 2.90 | test4_codec V2.2 s0 pay |
| OldNet | 16.33 | test4_codec V2.2 s0 net |
| OldEx | 6.6 | test4_codec V2.2 s0 expr |
| NofEx | 3.2 | test4_codec V2.2 no filter s0 expr |
| RefNet | 19.33 | test4_codec V2.2 refresh s0 net |
| NewNet | 5.09 | test4_codec klt_dct_a0.5 s2 net |
| NewEx | 6.1 | test4_codec klt_dct_a0.5 s2 expr |
| NewPo | 0.041 | test4_codec klt_dct_a0.5 s2 pose |
| OneNet | 12.00 | test4_codec klt_dct_a0.5 G1 s2 net |
| FiveNet | 3.72 | test4_codec klt_dct_a0.5 G5 s2 net |
| RedNet | 6.30 | test4_codec redundant s2 net |
| ScaNet | 5.51 | test4_codec scalar_diff_a0 s2 net |
| ScaEx | 5.4 | test4_codec scalar_diff_a0 s2 expr |
| ScaPo | 0.036 | test4_codec scalar_diff_a0 s2 pose |
| DctNet | 5.42 | test4_codec dct_only_a0 s2 net |
| DctEx | 4.5 | test4_codec dct_only_a0 s2 expr |
| DctPo | 0.033 | test4_codec dct_only_a0 s2 pose |
| UnwNet | 5.33 | test4_codec klt_dct_a0 s2 net |
| UnwEx | 4.9 | test4_codec klt_dct_a0 s2 expr |
| UnwPo | 0.033 | test4_codec klt_dct_a0 s2 pose |
| MScE | 5.35 | net rate of scalar_diff_a0 at matched expr |
| SScE | 4.7 | saving over scalar_diff_a0 at matched expr, % |
| SScELo | 3.5 | saving over scalar_diff_a0 at matched expr, % bootstrap |
| SScEHi | 5.9 | saving over scalar_diff_a0 at matched expr, % bootstrap |
| SScG | 10.1 | saving over scalar_diff_a0 at matched geom, % |
| SScGLo | 9.1 | saving over scalar_diff_a0 at matched geom, % bootstrap |
| SScGHi | 11.1 | saving over scalar_diff_a0 at matched geom, % bootstrap |
| SDcG | 6.7 | saving over dct_only_a0 at matched geom, % |
| SUwG | 6.2 | saving over klt_dct_a0 at matched geom, % |
| SOld | 68.9 | saving over V2.2, % |
| SOldLo | 68.3 | saving over V2.2, % bootstrap |
| SOldHi | 69.4 | saving over V2.2, % bootstrap |
| WithinOld | 34 | people at or below V2.2 expression error |
| ShareFrame | 98 | share of the saving over V2.2 already reached by the scalar comparator at equal expression error |
| NClip | 144 | rendered clips |
| RStU | 15.9 | test4_recon still nme_face |
| RStA | 3.19 | test4_recon still al_face |
| RStMc | -0.14 | test4_recon still mouth_ap_corr |
| RStSs | 0.49 | test4_recon still ssim |
| RStFp | 0.00 | test4_recon still pooled blink F1 |
| ROvU | 15.9 | test4_recon V2.2 nme_face |
| ROvA | 3.04 | test4_recon V2.2 al_face |
| ROvMc | 0.78 | test4_recon V2.2 mouth_ap_corr |
| ROvSs | 0.50 | test4_recon V2.2 ssim |
| ROvFp | 0.55 | test4_recon V2.2 pooled blink F1 |
| RThU | 15.5 | test4_recon 0.3.0 nme_face |
| RThA | 2.26 | test4_recon 0.3.0 al_face |
| RThMc | 0.84 | test4_recon 0.3.0 mouth_ap_corr |
| RThSs | 0.50 | test4_recon 0.3.0 ssim |
| RThFp | 0.64 | test4_recon 0.3.0 pooled blink F1 |
| RThBm | 95 | matched closures |
| RNrU | 15.8 | test4_recon no rigid nme_face |
| RNrA | 2.06 | test4_recon no rigid al_face |
| RNrMc | 0.89 | test4_recon no rigid mouth_ap_corr |
| RNrSs | 0.50 | test4_recon no rigid ssim |
| RNrFp | 0.84 | test4_recon no rigid pooled blink F1 |
| RNwU | 2.3 | test4_recon klt_dct_a0.5 s2 nme_face |
| RNwA | 2.06 | test4_recon klt_dct_a0.5 s2 al_face |
| RNwMc | 0.90 | test4_recon klt_dct_a0.5 s2 mouth_ap_corr |
| RNwSs | 0.77 | test4_recon klt_dct_a0.5 s2 ssim |
| RNwFp | 0.86 | test4_recon klt_dct_a0.5 s2 pooled blink F1 |
| RNwBm | 160 | matched closures |
| RUnU | 2.3 | test4_recon uncoded nme_face |
| RUnA | 2.06 | test4_recon uncoded al_face |
| RUnMc | 0.90 | test4_recon uncoded mouth_ap_corr |
| RUnSs | 0.77 | test4_recon uncoded ssim |
| RUnFp | 0.84 | test4_recon uncoded pooled blink F1 |
| RCsU | 2.4 | test4_recon klt_dct_a0.5 s6 nme_face |
| RCsA | 2.09 | test4_recon klt_dct_a0.5 s6 al_face |
| RCsMc | 0.88 | test4_recon klt_dct_a0.5 s6 mouth_ap_corr |
| RCsSs | 0.77 | test4_recon klt_dct_a0.5 s6 ssim |
| RCsFp | 0.82 | test4_recon klt_dct_a0.5 s6 pooled blink F1 |
| RCuA | 2.09 | test4_recon klt_dct_a0 s6 al_face |
| BlinkS | 198 | source closures, both eyes |
| BlinkP | 33 | people with a closure |
| DU | 13.2 | unaligned face error, 0.3.0 minus 0.4.0, points |
| DULo | 11.2 | unaligned face error, 0.3.0 minus 0.4.0, points bootstrap |
| DUHi | 15.4 | unaligned face error, 0.3.0 minus 0.4.0, points bootstrap |
| DUcount | 48 | people with lower unaligned error |
| DB | 0.30 | blink F1 difference per person |
| DBLo | 0.13 | blink F1 difference per person bootstrap |
| DBHi | 0.47 | blink F1 difference per person bootstrap |
| DA | 0.20 | aligned face error, 0.3.0 minus 0.4.0, points |
| DALo | 0.11 | aligned face error, 0.3.0 minus 0.4.0, points bootstrap |
| DAHi | 0.29 | aligned face error, 0.3.0 minus 0.4.0, points bootstrap |
| PRate | 1.0\times10^{-8} | Wilcoxon, Holm over three |
| PUnal | 2.1\times10^{-14} | Wilcoxon, Holm over three |
| PBlink | 2.8\times10^{-3} | Wilcoxon, Holm over three |
| NLfOldb | 49.3 | test4_net loss5 V2.2 budget 140 concealed % |
| OLfOldb | 664 | test4_net loss5 V2.2 budget 140 mean outage ms |
| NLfRefb | 4.9 | test4_net loss5 V2.2 refresh budget 140 concealed % |
| OLfRefb | 35 | test4_net loss5 V2.2 refresh budget 140 mean outage ms |
| NLfNewb | 4.9 | test4_net loss5 proposed budget 140 concealed % |
| OLfNewb | 105 | test4_net loss5 proposed budget 140 mean outage ms |
| NLfRedc | 0.3 | test4_net loss5 redundant budget 200 concealed % |
| NJhNewb | 26.7 | test4_net jitter100 proposed budget 140 concealed % |
| RefK | 9.7 | portrait JPEG kB |
| RefT | 1.30 | portrait over 60 s, kbps |
| LaCon | 2.26 | live4 % concealed |
| LbMed | 133 | live4 median capture to render |
| LbPn | 138 | live4 P99 |
| LiveF | 5838 | live frames |
| LiveN | 8 | live runs |
| TmPe | 17.2 | time4 size 256 perception |
| TmCo | 0.32 | time4 size 256 codec |
| TmRe | 6.5 | time4 size 256 render |
| TmBf | 38.5 | time4 size 256 both_fps |
| TmRs | 198 | time4 size 256 rss |
| TxBf | 25.0 | time4 size 512 both_fps |
| TmLo | 28.6 | slowest run |
| TmHi | 42.8 | fastest run |

## Values of the external evaluation, 43 people

Written by `research/analyze_external_baselines.py`. Expected values: `results/expected/external_numbers.tex`.

| Name | Value | Quantity | Table in `results/` |
|---|---|---|---|
| EPeople | 43 | people | external_baselines.csv |
| EClips | 129 | rendered clips | external_render_*.csv.gz |
| EAv | 22 | people scored with AV1 | external_av1_*.csv.gz |
| EFpMr | 4.82 | FAP-inspired: competitor rate at equal expression error, kbps | external_matched.csv |
| EFpMd | 6.2 | FAP-inspired: difference of FaceRelay-CPU at equal expression error, % | external_matched.csv |
| EFpMl | 5.1 | FAP-inspired: same, lower bound | external_matched.csv |
| EFpMh | 7.2 | FAP-inspired: same, upper bound | external_matched.csv |
| EFpMs | more | FAP-inspired: direction for FaceRelay-CPU | external_matched.csv |
| EFpMn | 2 | FAP-inspired: people where FaceRelay-CPU needs less | external_matched.csv |
| EFpGd | +1.0 | FAP-inspired: rate difference at equal mesh error, % | external_matched.csv |
| EFpGl | +0.1 | FAP-inspired: same, lower bound | external_matched.csv |
| EFpGh | +1.9 | FAP-inspired: same, upper bound | external_matched.csv |
| EPcMr | 4.89 | PCA: competitor rate at equal expression error, kbps | external_matched.csv |
| EPcMd | 4.0 | PCA: difference of FaceRelay-CPU at equal expression error, % | external_matched.csv |
| EPcMl | 3.1 | PCA: same, lower bound | external_matched.csv |
| EPcMh | 4.8 | PCA: same, upper bound | external_matched.csv |
| EPcMs | more | PCA: direction for FaceRelay-CPU | external_matched.csv |
| EPcMn | 4 | PCA: people where FaceRelay-CPU needs less | external_matched.csv |
| EPcGd | +1.0 | PCA: rate difference at equal mesh error, % | external_matched.csv |
| EPcGl | +0.4 | PCA: same, lower bound | external_matched.csv |
| EPcGh | +1.6 | PCA: same, upper bound | external_matched.csv |
| ETrMr | 4.03 | Trioux-inspired: competitor rate at equal expression error, kbps | external_matched.csv |
| ETrMd | 27.2 | Trioux-inspired: difference of FaceRelay-CPU at equal expression error, % | external_matched.csv |
| ETrMl | 26.0 | Trioux-inspired: same, lower bound | external_matched.csv |
| ETrMh | 28.4 | Trioux-inspired: same, upper bound | external_matched.csv |
| ETrMs | more | Trioux-inspired: direction for FaceRelay-CPU | external_matched.csv |
| ETrMn | 0 | Trioux-inspired: people where FaceRelay-CPU needs less | external_matched.csv |
| EFiMr | 5.44 | FAP-inspired, independent datagrams: competitor rate at equal expression error, kbps | external_matched.csv |
| EFiMd | 5.9 | FAP-inspired, independent datagrams: difference of FaceRelay-CPU at equal expression error, % | external_matched.csv |
| EFiMl | 5.0 | FAP-inspired, independent datagrams: same, lower bound | external_matched.csv |
| EFiMh | 6.8 | FAP-inspired, independent datagrams: same, upper bound | external_matched.csv |
| EFiMs | less | FAP-inspired, independent datagrams: direction for FaceRelay-CPU | external_matched.csv |
| EFiMn | 42 | FAP-inspired, independent datagrams: people where FaceRelay-CPU needs less | external_matched.csv |
| EFiGd | -10.7 | FAP-inspired, independent datagrams: rate difference at equal mesh error, % | external_matched.csv |
| EFiGl | -11.4 | FAP-inspired, independent datagrams: same, lower bound | external_matched.csv |
| EFiGh | -10.0 | FAP-inspired, independent datagrams: same, upper bound | external_matched.csv |
| EPiMr | 5.45 | PCA, independent datagrams: competitor rate at equal expression error, kbps | external_matched.csv |
| EPiMd | 6.7 | PCA, independent datagrams: difference of FaceRelay-CPU at equal expression error, % | external_matched.csv |
| EPiMl | 6.1 | PCA, independent datagrams: same, lower bound | external_matched.csv |
| EPiMh | 7.3 | PCA, independent datagrams: same, upper bound | external_matched.csv |
| EPiMs | less | PCA, independent datagrams: direction for FaceRelay-CPU | external_matched.csv |
| EPiMn | 39 | PCA, independent datagrams: people where FaceRelay-CPU needs less | external_matched.csv |
| EPiGd | -9.5 | PCA, independent datagrams: rate difference at equal mesh error, % | external_matched.csv |
| EPiGl | -9.9 | PCA, independent datagrams: same, lower bound | external_matched.csv |
| EPiGh | -9.2 | PCA, independent datagrams: same, upper bound | external_matched.csv |
| EAvDU | -0.37 | unaligned error, avatar minus AV1, points | external_matched.csv |
| EAvDUl | -0.62 | same, lower bound | external_matched.csv |
| EAvDUh | -0.12 | same, upper bound | external_matched.csv |
| EAvDM | +0.19 | mouth correlation, avatar minus AV1 | external_matched.csv |
| EAvDMl | +0.15 | same, lower bound | external_matched.csv |
| EAvDMh | +0.24 | same, upper bound | external_matched.csv |
| EPTr | 1.1\times10^{-12} | Holm-adjusted p, rate against Trioux-inspired | external_statistics.json |
| EPFp | 1.3\times10^{-11} | Holm-adjusted p, rate against FAP-inspired | external_statistics.json |
| EPPc | 1.6\times10^{-8} | Holm-adjusted p, rate against PCA | external_statistics.json |
| EPAm | 9.5\times10^{-7} | Holm-adjusted p, mouth correlation against AV1 | external_statistics.json |
| EPAu | 0.011 | Holm-adjusted p, unaligned error against AV1 | external_statistics.json |
| EFrL | 5.1 | FaceRelay-CPU: concealed at 5% loss, % | external_network_summary.csv, 140 ms |
| EFrLt | 105 | FaceRelay-CPU: recovery at 5% loss, ms | external_network_summary.csv, 140 ms |
| EFrB | 0.78 | FaceRelay-CPU: pooled blink F1 | external_baselines.csv |
| EFrBt | 163 | FaceRelay-CPU: recovery at burst loss, ms | external_network_summary.csv, 140 ms |
| EFrJ | 26.6 | FaceRelay-CPU: concealed at 100 ms jitter, % | external_network_summary.csv, 140 ms |
| EFrJt | 136 | FaceRelay-CPU: recovery at 100 ms jitter, ms | external_network_summary.csv, 140 ms |
| EFrR | 2.1 | FaceRelay-CPU: concealed with reordering, % | external_network_summary.csv, 140 ms |
| EFrRt | 101 | FaceRelay-CPU: recovery with reordering, ms | external_network_summary.csv, 140 ms |
| EFrX | 8.8 | FaceRelay-CPU: concealed, mixed impairment, % | external_network_summary.csv, 140 ms |
| EFrXt | 136 | FaceRelay-CPU: recovery, mixed impairment, ms | external_network_summary.csv, 140 ms |
| EFpL | 9.9 | FAP-inspired: concealed at 5% loss, % | external_network_summary.csv, 140 ms |
| EFpLt | 216 | FAP-inspired: recovery at 5% loss, ms | external_network_summary.csv, 140 ms |
| EFpB | 0.76 | FAP-inspired: pooled blink F1 | external_baselines.csv |
| EFpBt | 270 | FAP-inspired: recovery at burst loss, ms | external_network_summary.csv, 140 ms |
| EFpJ | 26.6 | FAP-inspired: concealed at 100 ms jitter, % | external_network_summary.csv, 140 ms |
| EFpJt | 136 | FAP-inspired: recovery at 100 ms jitter, ms | external_network_summary.csv, 140 ms |
| EFpR | 2.1 | FAP-inspired: concealed with reordering, % | external_network_summary.csv, 140 ms |
| EFpRt | 101 | FAP-inspired: recovery with reordering, ms | external_network_summary.csv, 140 ms |
| EFpX | 11.8 | FAP-inspired: concealed, mixed impairment, % | external_network_summary.csv, 140 ms |
| EFpXt | 187 | FAP-inspired: recovery, mixed impairment, ms | external_network_summary.csv, 140 ms |
| EPcL | 9.9 | PCA: concealed at 5% loss, % | external_network_summary.csv, 140 ms |
| EPcLt | 216 | PCA: recovery at 5% loss, ms | external_network_summary.csv, 140 ms |
| EPcB | 0.78 | PCA: pooled blink F1 | external_baselines.csv |
| EPcBt | 270 | PCA: recovery at burst loss, ms | external_network_summary.csv, 140 ms |
| EPcJ | 26.6 | PCA: concealed at 100 ms jitter, % | external_network_summary.csv, 140 ms |
| EPcJt | 136 | PCA: recovery at 100 ms jitter, ms | external_network_summary.csv, 140 ms |
| EPcR | 2.1 | PCA: concealed with reordering, % | external_network_summary.csv, 140 ms |
| EPcRt | 101 | PCA: recovery with reordering, ms | external_network_summary.csv, 140 ms |
| EPcX | 11.8 | PCA: concealed, mixed impairment, % | external_network_summary.csv, 140 ms |
| EPcXt | 187 | PCA: recovery, mixed impairment, ms | external_network_summary.csv, 140 ms |
| ETrL | 6.2 | Trioux-inspired: concealed at 5% loss, % | external_network_summary.csv, 140 ms |
| ETrLt | 174 | Trioux-inspired: recovery at 5% loss, ms | external_network_summary.csv, 140 ms |
| ETrB | 0.73 | Trioux-inspired: pooled blink F1 | external_baselines.csv |
| ETrBt | 219 | Trioux-inspired: recovery at burst loss, ms | external_network_summary.csv, 140 ms |
| ETrJ | 31.7 | Trioux-inspired: concealed at 100 ms jitter, % | external_network_summary.csv, 140 ms |
| ETrJt | 215 | Trioux-inspired: recovery at 100 ms jitter, ms | external_network_summary.csv, 140 ms |
| ETrR | 2.5 | Trioux-inspired: concealed with reordering, % | external_network_summary.csv, 140 ms |
| ETrRt | 164 | Trioux-inspired: recovery with reordering, ms | external_network_summary.csv, 140 ms |
| ETrX | 10.5 | Trioux-inspired: concealed, mixed impairment, % | external_network_summary.csv, 140 ms |
| ETrXt | 202 | Trioux-inspired: recovery, mixed impairment, ms | external_network_summary.csv, 140 ms |
| ELpU | 0.8 | LivePortrait: unaligned face error, % | external_liveportrait.csv |
| ELpA | 0.78 | LivePortrait: aligned face error, % | external_liveportrait.csv |
| ELpM | 0.97 | LivePortrait: mouth-opening correlation | external_liveportrait.csv |
| ELpS | 0.90 | LivePortrait: SSIM | external_liveportrait.csv |
| ELsU | 2.2 | FaceRelay-CPU on the LivePortrait frames: unaligned face error, % | external_liveportrait.csv |
| ELsA | 2.01 | FaceRelay-CPU on the LivePortrait frames: aligned face error, % | external_liveportrait.csv |
| ELsM | 0.93 | FaceRelay-CPU on the LivePortrait frames: mouth-opening correlation | external_liveportrait.csv |
| ELsS | 0.79 | FaceRelay-CPU on the LivePortrait frames: SSIM | external_liveportrait.csv |
| ELpT | 12.9 | LivePortrait: seconds per frame, two cores | external_liveportrait.csv |
| ELpR | 1.5 | LivePortrait: peak memory on two cores, GiB | external_liveportrait.csv |
| ELpW | 520 | LivePortrait: weights, MB | external_liveportrait.csv |
| ELpF | 17 | LivePortrait: seconds per frame, one core | external_liveportrait_onecore.json |
| EFrNet | 5.12 | FaceRelay-CPU: network rate, kbps | external_baselines.csv |
| EFrPay | 2.48 | FaceRelay-CPU: payload rate, kbps | external_baselines.csv |
| EFrEx | 6.2 | FaceRelay-CPU: expression MAE, 1e-3 | external_baselines.csv |
| EFrPo | 0.041 | FaceRelay-CPU: pose MAE, degrees | external_baselines.csv |
| EFrGe | 1.5 | FaceRelay-CPU: mesh error, 1e-3 eye distances | external_baselines.csv |
| EFrU | 2.2 | FaceRelay-CPU: unaligned face error, % | external_baselines.csv |
| EFrA | 1.99 | FaceRelay-CPU: aligned face error, % | external_baselines.csv |
| EFrM | 0.89 | FaceRelay-CPU: mouth-opening correlation | external_baselines.csv |
| EFrS | 0.78 | FaceRelay-CPU: SSIM | external_baselines.csv |
| EFrF | 36 | FaceRelay-CPU: frames per second, one core | external_baselines.csv |
| EFrRs | 194 | FaceRelay-CPU: peak memory, MiB | external_baselines.csv |
| EFrW | 67 | FaceRelay-CPU: coding wait, ms | external_baselines.csv |
| EFpNet | 4.94 | FAP-inspired: network rate, kbps | external_baselines.csv |
| EFpPay | 2.30 | FAP-inspired: payload rate, kbps | external_baselines.csv |
| EFpEx | 5.6 | FAP-inspired: expression MAE, 1e-3 | external_baselines.csv |
| EFpPo | 0.036 | FAP-inspired: pose MAE, degrees | external_baselines.csv |
| EFpGe | 1.7 | FAP-inspired: mesh error, 1e-3 eye distances | external_baselines.csv |
| EFpU | 2.3 | FAP-inspired: unaligned face error, % | external_baselines.csv |
| EFpA | 2.00 | FAP-inspired: aligned face error, % | external_baselines.csv |
| EFpM | 0.89 | FAP-inspired: mouth-opening correlation | external_baselines.csv |
| EFpS | 0.78 | FAP-inspired: SSIM | external_baselines.csv |
| EFpF | 37 | FAP-inspired: frames per second, one core | external_baselines.csv |
| EFpRs | 196 | FAP-inspired: peak memory, MiB | external_baselines.csv |
| EFpW | 67 | FAP-inspired: coding wait, ms | external_baselines.csv |
| EPcNet | 4.85 | PCA: network rate, kbps | external_baselines.csv |
| EPcPay | 2.21 | PCA: payload rate, kbps | external_baselines.csv |
| EPcEx | 6.8 | PCA: expression MAE, 1e-3 | external_baselines.csv |
| EPcPo | 0.035 | PCA: pose MAE, degrees | external_baselines.csv |
| EPcGe | 1.8 | PCA: mesh error, 1e-3 eye distances | external_baselines.csv |
| EPcU | 2.2 | PCA: unaligned face error, % | external_baselines.csv |
| EPcA | 2.00 | PCA: aligned face error, % | external_baselines.csv |
| EPcM | 0.89 | PCA: mouth-opening correlation | external_baselines.csv |
| EPcS | 0.78 | PCA: SSIM | external_baselines.csv |
| EPcF | 36 | PCA: frames per second, one core | external_baselines.csv |
| EPcRs | 195 | PCA: peak memory, MiB | external_baselines.csv |
| EPcW | 67 | PCA: coding wait, ms | external_baselines.csv |
| ETrNet | 4.22 | Trioux-inspired: network rate, kbps | external_baselines.csv |
| ETrPay | 2.24 | Trioux-inspired: payload rate, kbps | external_baselines.csv |
| ETrEx | 5.2 | Trioux-inspired: expression MAE, 1e-3 | external_baselines.csv |
| ETrPo | 0.065 | Trioux-inspired: pose MAE, degrees | external_baselines.csv |
| ETrGe | 3.0 | Trioux-inspired: mesh error, 1e-3 eye distances | external_baselines.csv |
| ETrU | 2.3 | Trioux-inspired: unaligned face error, % | external_baselines.csv |
| ETrA | 2.01 | Trioux-inspired: aligned face error, % | external_baselines.csv |
| ETrM | 0.89 | Trioux-inspired: mouth-opening correlation | external_baselines.csv |
| ETrS | 0.77 | Trioux-inspired: SSIM | external_baselines.csv |
| ETrF | 53 | Trioux-inspired: frames per second, one core | external_baselines.csv |
| ETrRs | 212 | Trioux-inspired: peak memory, MiB | external_baselines.csv |
| ETrW | 100 | Trioux-inspired: coding wait, ms | external_baselines.csv |
| EFiNet | 5.58 | FAP-inspired, independent datagrams: network rate, kbps | external_baselines.csv |
| EFiPay | 2.94 | FAP-inspired, independent datagrams: payload rate, kbps | external_baselines.csv |
| EFiEx | 5.6 | FAP-inspired, independent datagrams: expression MAE, 1e-3 | external_baselines.csv |
| EFiPo | 0.036 | FAP-inspired, independent datagrams: pose MAE, degrees | external_baselines.csv |
| EFiGe | 1.7 | FAP-inspired, independent datagrams: mesh error, 1e-3 eye distances | external_baselines.csv |
| EPiNet | 5.40 | PCA, independent datagrams: network rate, kbps | external_baselines.csv |
| EPiPay | 2.76 | PCA, independent datagrams: payload rate, kbps | external_baselines.csv |
| EPiEx | 6.8 | PCA, independent datagrams: expression MAE, 1e-3 | external_baselines.csv |
| EPiPo | 0.035 | PCA, independent datagrams: pose MAE, degrees | external_baselines.csv |
| EPiGe | 1.8 | PCA, independent datagrams: mesh error, 1e-3 eye distances | external_baselines.csv |
| EArNet | 5.49 | AV1, rate-matched setting: network rate, kbps | external_baselines.csv |
| EArU | 2.6 | AV1, rate-matched setting: unaligned face error, % | external_baselines.csv |
| EArA | 2.54 | AV1, rate-matched setting: aligned face error, % | external_baselines.csv |
| EArB | 0.49 | AV1, rate-matched setting: pooled blink F1 | external_baselines.csv |
| EArM | 0.75 | AV1, rate-matched setting: mouth-opening correlation | external_baselines.csv |
| EArS | 0.80 | AV1, rate-matched setting: SSIM | external_baselines.csv |
| EAqNet | 14.51 | AV1, quality-matched setting: network rate, kbps | external_baselines.csv |
| EAqU | 1.3 | AV1, quality-matched setting: unaligned face error, % | external_baselines.csv |
| EAqA | 1.69 | AV1, quality-matched setting: aligned face error, % | external_baselines.csv |
| EAqB | 0.86 | AV1, quality-matched setting: pooled blink F1 | external_baselines.csv |
| EAqM | 0.94 | AV1, quality-matched setting: mouth-opening correlation | external_baselines.csv |
| EAqS | 0.89 | AV1, quality-matched setting: SSIM | external_baselines.csv |
| EArF | 704 | AV1, rate-matched setting: frames per second, one core | external_baselines.csv |
| EArRs | 384 | AV1, rate-matched setting: peak memory, MiB | external_baselines.csv |
| EFsU | 2.2 | FaceRelay-CPU on the 22 AV1 people: unaligned face error, % | external_av1_*.csv.gz, external_render_*.csv.gz |
| EFsM | 0.94 | FaceRelay-CPU on the 22 AV1 people: mouth-opening correlation | external_av1_*.csv.gz, external_render_*.csv.gz |
| EFsS | 0.78 | FaceRelay-CPU on the 22 AV1 people: SSIM | external_av1_*.csv.gz, external_render_*.csv.gz |
| EFsB | 0.78 | FaceRelay-CPU on the 22 AV1 people: pooled blink F1 | external_av1_*.csv.gz, external_render_*.csv.gz |
| EClos | 167 | source eyelid closures, all clips | external_render_*.csv.gz |
