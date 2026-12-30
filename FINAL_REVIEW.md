# Final review of the 0.4.0 repository

Written during release preparation by the same AI system that wrote the software, so it is not an independent review.

## What the evidence supports

- Three-frame self-contained datagrams cut the network rate by 68.9% against the sequential baseline and limit a loss to its own datagram.
- Head shift and size in the stream reduce unaligned face error from 15.5% to 2.3%.
- The complete pipeline runs faster than real time on one CPU core at 256 x 256, from file to file.

## Strongest objections

1. The conceptual step is small. Grouping accounts for 98% of the saving, and transform coding of facial parameters dates from the 1990s.
2. The geometry weight, which the manuscript title names, has no visible effect in rendered video.
3. All three motion coders of the external evaluation need less rate at equal expression error.
4. Those coders are readings of published ideas and not the original systems.
5. No person judged the output, and the landmark model both supplies the input and scores the result.
6. Studio recordings only. No live network.

## Checks

The commands and outcomes of the last validation are in the release validation report. In short: `make test`, `make stats` and `make check` must pass on a clean extraction before a release.
