"""Fixed receiver-resident model: a linear transform and integer entropy tables, fitted on CPU."""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np

from facerelay_cpu.block.rangecoder import LIMIT, SYMBOLS, TOTAL
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel, ChannelKind, select_channels

STEPS = (0.004, 0.006, 0.009, 0.0135, 0.02, 0.03, 0.045, 0.0675)
GROUPS = (1, 2, 3, 5)
CLASSES = 40
SCALES = np.geomspace(0.05, 60.0, CLASSES)       # Laplacian scale in quantizer steps


def laplacian_tables() -> np.ndarray:
    """Cumulative integer frequencies for each scale class; every symbol keeps a nonzero count."""
    values = np.arange(-LIMIT, LIMIT + 1)
    rows = []
    for scale in SCALES:
        upper = np.exp(-(np.abs(values) - 0.5) / scale)
        lower = np.exp(-(np.abs(values) + 0.5) / scale)
        p = np.where(values == 0, 1 - np.exp(-0.5 / scale), (upper - lower) / 2)
        p = np.append(p, np.exp(-(LIMIT + 0.5) / scale))
        counts = np.maximum(1, np.floor(p / p.sum() * (TOTAL - SYMBOLS))).astype(np.int64)
        counts[LIMIT] += TOTAL - counts.sum()
        rows.append(np.concatenate(([0], np.cumsum(counts))))
    return np.array(rows, dtype=np.int32)


class BlockModel:
    """temporal: "dct" (the proposed code), "none" (each frame alone) or "diff" (differences of quantized values).
    The last two exist so that comparators share every other part of the codec."""

    def __init__(self, names, forward, inverse, classes, tables, temporal: str = "dct") -> None:
        if temporal not in ("dct", "none", "diff"):
            raise CodecError("Temporal mode must be dct, none or diff.")
        self.temporal = temporal
        self.names = tuple(str(n) for n in names)
        self.forward, self.inverse = np.asarray(forward, float), np.asarray(inverse, float)
        self.classes = np.asarray(classes, np.uint8)        # [group][step][frequency][component]
        self.tables = [list(map(int, row)) for row in tables]
        n = len(self.names)
        if self.forward.shape != (n, n) or self.inverse.shape != (n, n) or self.classes.shape != (len(GROUPS), len(STEPS), max(GROUPS), n):
            raise CodecError("Block model arrays do not match the channel schema.")
        digest = hashlib.sha256()
        for part in (",".join(self.names).encode(), self.forward.astype(">f8").tobytes(), self.inverse.astype(">f8").tobytes(),
                     self.classes.tobytes(), np.asarray(tables, ">i4").tobytes()):
            digest.update(part)
        if temporal != "dct":
            digest.update(temporal.encode())
        self.identifier = digest.digest()[:8]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, names=np.array(self.names), forward=self.forward, inverse=self.inverse,
                            classes=self.classes, tables=np.array(self.tables, np.int32), temporal=np.array(self.temporal))

    @classmethod
    def load(cls, path: Path) -> "BlockModel":
        with np.load(path, allow_pickle=False) as d:
            return cls(d["names"], d["forward"], d["inverse"], d["classes"], d["tables"], str(d["temporal"]) if "temporal" in d.files else "dct")


@lru_cache(maxsize=1)
def default_model() -> BlockModel:
    return BlockModel.load(Path(__file__).parent / "data" / "grid_fit8.npz")


@lru_cache(maxsize=1)
def rigid_model() -> BlockModel:
    """Release 0.4 model: 37 controls, that is the 34 of release 0.3 plus head shift and scale."""
    return BlockModel.load(Path(__file__).parent / "data" / "rigid_v4.npz")


def rigid_channels() -> tuple[Channel, ...]:
    extra = tuple(Channel(name, ChannelKind.POSE, 8, -bound, bound) for name, bound in (("shiftX", 4.0), ("shiftY", 4.0), ("logScale", 2.0)))
    return select_channels("EXPRESSION_POSE") + extra


def dct_matrix(size: int) -> np.ndarray:
    k, n = np.arange(size)[:, None], np.arange(size)[None]
    matrix = np.sqrt(2 / size) * np.cos(np.pi * (2 * n + 1) * k / (2 * size))
    matrix[0] /= np.sqrt(2)
    return matrix


def fit_classes(forward: np.ndarray, residual_sessions: list[np.ndarray], temporal: str = "dct") -> np.ndarray:
    """Laplacian class of every symbol position, from its mean magnitude on the fitting people."""
    size = forward.shape[1]
    classes = np.zeros((len(GROUPS), len(STEPS), max(GROUPS), size), np.uint8)
    for g, group in enumerate(GROUPS):
        blocks = np.concatenate([(r @ forward)[:len(r) // group * group].reshape(-1, group, size) for r in residual_sessions])
        for s, step in enumerate(STEPS):
            if temporal == "dct":
                scale = np.abs(np.einsum("fg,bgk->bfk", dct_matrix(group), blocks)).mean(0) / step
            else:
                tokens = np.rint(blocks / step)
                if temporal == "diff":
                    tokens = np.concatenate((tokens[:, :1], np.diff(tokens, axis=1)), 1)
                scale = np.abs(tokens).mean(0)
            classes[g, s, :group] = np.abs(np.log(np.maximum(scale, 1e-9))[..., None] - np.log(SCALES)).argmin(-1)
    return classes


def fit_model(names, residual_sessions: list[np.ndarray], weight: np.ndarray, temporal: str = "dct", spatial: bool = True) -> BlockModel:
    """residual_sessions: per-person arrays of (state - reference state). weight: positive-definite distortion metric.
    Without the spatial transform only the diagonal of the metric is used, as a step size per control."""
    if not spatial:
        weight = np.diag(np.diag(weight))
    values, vectors = np.linalg.eigh(weight)
    if values.min() <= 0:
        raise CodecError("Distortion metric must be positive definite.")
    root = vectors @ np.diag(np.sqrt(values)) @ vectors.T
    inverse_root = vectors @ np.diag(1 / np.sqrt(values)) @ vectors.T
    basis = np.eye(len(weight))
    if spatial:
        stacked = np.concatenate(residual_sessions) @ root
        basis = np.linalg.eigh(stacked.T @ stacked / len(stacked))[1][:, ::-1]
    forward, inverse = root @ basis, basis.T @ inverse_root
    return BlockModel(names, forward, inverse, fit_classes(forward, residual_sessions, temporal), laplacian_tables(), temporal)
