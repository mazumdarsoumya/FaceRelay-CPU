# Contributing

Issues and pull requests are welcome once the repository is public.

## Set-up

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[perception,plots,research,dev]" -c constraints.txt
make test stats check
```

## Rules

- CPU only. No dependency may require CUDA, ROCm, MPS or a TPU.
- SCL1 and SCL2 streams must stay readable. A change to the bytes needs a new version number in the session header, never a silent change.
- Do not edit `research/protocols/`, `results/` or the frozen settings. New experiments get new files, a protocol written before testing, and people that no earlier step has used.
- Report unfavourable results.
- Never add recordings, portraits, landmark files, prepared profiles, pretrained weights or images of corpus speakers.
- Add a test for every fix. Run `make lint`.

## Reporting a problem

Give the command, the full output, `facerelay doctor` and the operating system. Do not attach a video or photograph of a person.
