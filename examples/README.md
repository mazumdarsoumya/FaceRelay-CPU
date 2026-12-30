# Reproducible examples

Author: Soumya Mazumdar · [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar)

All commands run from the repository root after installation.

```bash
facerelay demo --frames 180 --seed 42
facerelay demo --frames 180 --packet-loss 0.05 --intra-interval 10 --concealment decay --output outputs/loss
facerelay encode synthetic outputs/mouth.scl --channel-set MOUTH_ONLY --quant-bits 5 --smoothing none
facerelay decode outputs/mouth.scl outputs/mouth.csv
facerelay inspect outputs/mouth.scl --limit 2
facerelay benchmark synthetic --frames 180 --profile --output outputs/synthetic_benchmark
facerelay compare synthetic --frames 180 --no-render --output outputs/synthetic_baselines --plots
facerelay experiment synthetic --frames 180 --quant-bits 4 6 8 --packet-loss 0 0.05 --intra-interval 10 30 --no-render --output outputs/synthetic_sweep --plots
```

These are synthetic codec exercises, not human-face performance benchmarks. Generated data belong under outputs/ and are excluded from version control.
