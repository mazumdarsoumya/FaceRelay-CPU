# CPU benchmarks

## Machine

Two-core virtual machine, Linux x86-64, 15 GB of memory, no GPU. The processor reports itself as "Intel(R) Xeon(R) Processor @ 2.60GHz", family 6, model 106, stepping 6. The hypervisor hides the exact product name. Python 3.12.3, NumPy 1.26.4, OpenCV 4.11.0.86, MediaPipe 0.10.32.

## Offline throughput, one core

`research/time4.py`, pinned with `taskset`, nothing else running. Three CREMA-D people, 600 frames each, three repeats. Input 480 x 360. Timed from reading the input file to writing the output file, sender and receiver in one process. Raw data: `results/time4.json`.

| Quantity | 256 x 256 output | 512 x 512 output |
|---|---:|---:|
| End to end | 38.5 frames/s (28.6 to 42.8) | 25.0 frames/s |
| Landmarks | 17.2 ms per frame | |
| Coding and decoding | 0.32 ms per frame | |
| Rendering | 6.5 ms per frame | |
| Peak memory of the process | 198 MiB | |

Reading and writing video make up the rest. The renderer's speed is not the pipeline's speed.

The external evaluation repeated the measurement for all motion coders with its own script (`results/external_timing.json`). There FaceRelay-CPU reached 36 frames/s and 194 MiB. The two runs differ in people, day and script, and the machine is shared, so compare methods only within one table.

## Paced run over local UDP

`research/live4.py`: two processes on the same machine, both cores available, UDP sockets on the loopback interface. The sender reads a file at capture pace. The receiver plays out each block at a fixed margin after its nominal arrival. Eight runs, 5838 frames, four people, two margins. Raw data: `results/live4.json`.

| Margin | Median, frame arrival to rendered frame | 99th percentile | Concealed |
|---|---:|---:|---:|
| 60 ms | 133 ms | 138 ms | 0% |
| 40 ms | | | 2.26% |

The three-frame wait is 67 ms at 30 frames/s and is included, as is the margin. Camera capture, display, a second machine and an Internet path are not. At the 40 ms margin frames were concealed because the sender stalled.

## Other methods

AV1 at 704 frames/s is encoding plus decoding of the low-resolution, quarter-rate video, counted over all source frames. It includes no face analysis. LivePortrait ran at 0.060 frames/s on one core, 1563 MiB, measured on 4 frames after loading. The quality run used two cores and took about 13 s per frame.
