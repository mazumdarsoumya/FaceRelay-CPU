# Limitations

## Findings that count against the method

- Grouping three frames gives about 98% of the saving over the sequential baseline. A scalar coder with the same datagrams gets most of the benefit.
- The geometry weighting lowers rate at equal mesh error by 6.2% and raises it by about 2% at equal expression error. No visible benefit was established: at a coarse step the weighted and unweighted transforms give the same aligned error, 2.09%.
- Predictive coders need less rate when datagrams may depend on each other: 6.2% and 4.0% at equal expression error.
- Half-rate updates with interpolation need less rate, less computation and give a lower expression error, at 33 ms more delay and twice the mesh error.
- Under strong jitter and a 140 ms budget the three-frame code conceals 26.7% of frames.
- LivePortrait is far more accurate. AV1 at 14.51 kbps is also more accurate and shows the real mouth.

## Evidence

- No human judged the output.
- The landmark model supplies the input and scores the result, which can hide its own bias.
- Frontal studio recordings, scripted English, three corpora. No webcam, poor light, occlusion or large head turns. Demographic balance was not analysed.
- No live call and no Internet path. Loss and delay come from a simulator, plus one paced run on a single machine.
- The FAP-inspired, PCA and Trioux-inspired coders are readings of published ideas inside this project's framing. The full text of Trioux et al. (2025) was not available, so that coder follows the abstract. The original systems may do better.
- LivePortrait was scored on six people and 300 frames, with this project's crop in place of its face detector. AV1 was scored on 22 people and not under loss.
- One type of processor.

## System

- No audio, teeth or tongue. Gaze is not sent.
- The background moves with the head, since the whole picture is shifted.
- Constant frame rate only. Variable-rate video must be resampled first.
- One portrait, one speaker.
- Datagrams are neither authenticated nor encrypted.
- MediaPipe output may differ slightly between processors, which would change the motion bytes.
