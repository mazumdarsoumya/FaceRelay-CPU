"""Write or verify CHECKSUMS.sha256 for the files of a release. usage: checksums.py write | verify"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "CHECKSUMS.sha256"
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "outputs", "work", "build", "dist", ".ipynb_checkpoints"}


def files():
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if path.is_file() and path != LIST and not SKIP & set(relative.parts) and not any(p.endswith(".egg-info") for p in relative.parts):
            yield relative.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()


if sys.argv[1:] == ["write"]:
    rows = list(files())
    LIST.write_text("".join(f"{digest}  {name}\n" for name, digest in rows), encoding="utf-8")
    print(len(rows), "files listed")
elif sys.argv[1:] == ["verify"]:
    listed = {line[66:]: line[:64] for line in LIST.read_text(encoding="utf-8").splitlines()}
    present = dict(files())
    changed = sorted(n for n in listed if n in present and present[n] != listed[n])
    missing, extra = sorted(set(listed) - set(present)), sorted(set(present) - set(listed))
    for title, names in (("changed", changed), ("missing", missing), ("not listed", extra)):
        for name in names:
            print(f"{title}: {name}")
    print(f"{len(listed) - len(changed) - len(missing)} of {len(listed)} listed files verified")
    sys.exit(bool(changed or missing))
else:
    sys.exit(__doc__)
