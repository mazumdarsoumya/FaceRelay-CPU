"""Compare the numbers printed in README.md with the stored results. Standard library only.

Each entry is (text that must appear in README.md, value name). The value names come from
results/numbers4.csv (48 people) and results/expected/external_numbers.tex (43 people)."""
import csv
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
values = {r["macro"]: r["printed"] for r in csv.DictReader(open(ROOT / "results/numbers4.csv", encoding="utf-8"))}
values |= dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (ROOT / "results/expected/external_numbers.tex").read_text(encoding="utf-8")))
raw = {r["macro"]: float(r["value"]) for r in csv.DictReader(open(ROOT / "results/numbers4.csv", encoding="utf-8")) if re.fullmatch(r"-?[\d.]+(e-?\d+)?", r["value"])}
external = {r["method"]: r for r in csv.DictReader(open(ROOT / "results/external_baselines.csv", encoding="utf-8"))}
for name, row in external.items():
    for column, text in row.items():
        values[f"{name}/{column}"] = text

ROWS = [  # table rows: every cell is checked
    ("| Scalar coding | {ScaNet} | {ScaEx} | {ScaPo} |"), ("| Temporal transform | {DctNet} | {DctEx} | {DctPo} |"),
    ("| Unweighted transform | {UnwNet} | {UnwEx} | {UnwPo} |"), ("| FaceRelay-CPU | {NewNet} | {NewEx} | {NewPo} |"),
    ("| Motionless portrait | {RStU} | {RStA} | {RStMc} | {RStFp} | {RStSs} |"), ("| Sequential baseline | {ROvU} | {ROvA} | {ROvMc} | {ROvFp} | {ROvSs} |"),
    ("| FaceRelay-CPU | {RNwU} | {RNwA} | {RNwMc} | {RNwFp} | {RNwSs} |"), ("| Uncoded motion, same renderer | {RUnU} | {RUnA} | {RUnMc} | {RUnFp} | {RUnSs} |"),
    ("| FaceRelay-CPU | {EFrNet} | {EFrEx} | {EFrGe} | {EFrW} | {EFrL} | {EFrLt} | {EFrF} |"), ("| FAP-inspired, predictive | {EFpNet} | {EFpEx} | {EFpGe} | {EFpW} | {EFpL} | {EFpLt} | {EFpF} |"),
    ("| PCA, predictive | {EPcNet} | {EPcEx} | {EPcGe} | {EPcW} | {EPcL} | {EPcLt} | {EPcF} |"), ("| Trioux-inspired, half rate | {ETrNet} | {ETrEx} | {ETrGe} | {ETrW} | {ETrL} | {ETrLt} | {ETrF} |"),
    ("| {EArNet} | 2.56 | {EArM} | {EArB} | {EArS} |"), ("| {EAqNet} | 1.27 | {EAqM} | {EAqB} | {EAqS} |"), ("| not applicable | 0.78 | {ELpM} | 1.00 | {ELpS} |"),
    ("| Throughput at 256 x 256 output | {TmBf} frames/s ({TmLo} to {TmHi} over nine runs) |"), ("| Throughput at 512 x 512 output | {TxBf} frames/s |"),
    ("| Landmarks | {TmPe} ms per frame |"), ("| Coding and decoding | {TmCo} ms per frame |"), ("| Rendering, 256 x 256 | {TmRe} ms per frame |"), ("| Peak memory | {TmRs} MiB |"),
    ("{LbMed} ms median, {LbPn} ms at the 99th percentile")]
SENTENCES = [
    "{NP} CREMA-D actors, 471 clips", "{EPeople} other CREMA-D actors", "turns {OldPay} kbps of motion into {OldNet} kbps", "needs {OldNet} kbps. FaceRelay-CPU needs {SOld}% less",
    "about {ShareFrame}% of that saving", "reaches {MScE} kbps at the same expression error", "a further {SScE}% (95% interval {SScELo} to {SScEHi})", "needs {SUwG}% less rate than the unweighted",
    "Rendered video, {NClip} clips", "it needs {EFpMd}% more than the FAP-inspired coder, {EPcMd}% more than PCA and {ETrMd}% more", "needs {EFiMd}% less than FAP-inspired and {EPiMd}% less than PCA",
    "FaceRelay-CPU has {EFsU}% unaligned error, {EFsM} mouth correlation and {EFsS} SSIM", "FaceRelay-CPU has {ELsU}% unaligned error, {ELsM} mouth correlation and {ELsS} SSIM",
    "about {ELpF} s per frame and {ELpW} MB of weights", "conceals {NLfOldb}% of frames in outages averaging {OLfOldb} ms", "conceals {NLfNewb}% in outages of {OLfNewb} ms",
    "at {RedNet} kbps and a 200 ms budget, {NLfRedc}% are concealed", "misses {NJhNewb}% of frames", "40 ms margin {LaCon}% of frames"]

readme = (ROOT / "README.md").read_text(encoding="utf-8")
failures = []
count = 0
for template in ROWS + SENTENCES:
    count += len(re.findall(r"\{(\w+)\}", template))
    expected = re.sub(r"\{(\w+)\}", lambda m: values[m[1]], template)
    if expected not in readme:
        failures.append(expected)
literals = {"AV1, rate-matched (192 1/4 q63)": "2.56", "AV1, quality-matched (256 1/1 q63)": "1.27", "LivePortrait (6 people, 300 frames)": "0.78"}
for name, printed in literals.items():
    count += 1
    if f"{float(external[name]['unaligned_nme_pct']):.2f}" != printed:
        failures.append(f"{name}: unaligned error {external[name]['unaligned_nme_pct']}")
if failures:
    print("README.md disagrees with results/:", *failures, sep="\n  ")
    sys.exit(1)
print(f"{count} values in README.md agree with results/")
