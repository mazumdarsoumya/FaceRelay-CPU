import csv
from pathlib import Path

from facerelay_cpu.errors import MediaError


def plot_experiments(csv_path: Path, output: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MediaError("Plotting requires: python -m pip install -e '.[plots]'") from exc
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise MediaError("Experiment CSV contains no measurements.")
    output.mkdir(parents=True, exist_ok=True)
    specifications = [
        ("quant_bits", "packet_kbps", "Quantization bits", "Facial packet rate (kbps)", "bitrate_vs_quantization"),
        ("packet_kbps", "normalized_mae", "Facial packet rate (kbps)", "Normalized semantic MAE", "error_vs_bitrate"),
        ("change_threshold", "packet_kbps", "Change threshold (token steps)", "Facial packet rate (kbps)", "bitrate_vs_threshold"),
        ("packet_loss", "normalized_mae", "Configured packet-loss probability", "Normalized semantic MAE", "loss_vs_error"),
        ("packet_loss", "resynchronization_ms", "Configured packet-loss probability", "Mean recovery delay (ms)", "loss_vs_recovery"),
        ("intra_interval", "normalized_mae", "Intra interval (0 = disabled)", "Normalized semantic MAE", "intra_vs_robustness"),
    ]
    paths = []
    for xkey, ykey, xlabel, ylabel, name in specifications:
        valid = [row for row in rows if row.get(xkey) not in (None, "") and row.get(ykey) not in (None, "")]
        if not valid:
            continue
        fig, axis = plt.subplots(figsize=(6.5, 4.3), layout="constrained")
        groups = sorted({row.get("channel_set", "") + " / " + row.get("entropy", "") for row in valid})
        for group in groups:
            selected = [row for row in valid if row.get("channel_set", "") + " / " + row.get("entropy", "") == group]
            axis.scatter([float(r[xkey]) for r in selected], [float(r[ykey]) for r in selected], label=group, alpha=0.8, s=28)
        axis.set(xlabel=xlabel, ylabel=ylabel, title="Synthetic measurements" if all(r.get("source_kind") == "synthetic" for r in rows) else "Measured semantic streaming results")
        axis.grid(alpha=0.22)
        if len(groups) <= 8:
            axis.legend(fontsize=8)
        for suffix in ("png", "pdf"):
            path = output / (name + "." + suffix)
            fig.savefig(path, dpi=180)
            paths.append(path.name)
        plt.close(fig)
    first = rows[0]
    for name, keys, ylabel in (
        ("latency_breakdown", ["mediapipe_mean_ms", "encode_mean_ms", "entropy_mean_ms", "packetization_mean_ms", "decode_mean_ms", "render_mean_ms"], "Measured mean stage latency (ms)"),
        ("payload_composition", ["payload_bytes", "packet_bytes", "container_bytes"], "Serialized bytes"),
    ):
        keys = [k for k in keys if first.get(k) not in (None, "")]
        fig, axis = plt.subplots(figsize=(7, 4.3), layout="constrained")
        if name == "payload_composition" and "container_bytes" in keys:
            payload_bytes = float(first["payload_bytes"])
            packet_overhead = float(first["packet_bytes"]) - payload_bytes
            container_overhead = float(first["container_bytes"]) - float(first["packet_bytes"])
            bottom = 0.0
            for label, value, color in (("Semantic payload", payload_bytes, "#167c80"),
                                        ("Packet header + CRC", packet_overhead, "#e2a64b"),
                                        ("Schema + END", container_overhead, "#6a7298")):
                axis.bar(["Actual .scl file"], [value], bottom=bottom, label=label, color=color)
                bottom += value
            axis.legend(fontsize=9)
        else:
            axis.bar([k.replace("_mean_ms", "").replace("_bytes", "") for k in keys], [float(first[k]) for k in keys], color="#167c80")
        axis.set(ylabel=ylabel, title=f"Measured run: {first['run_id']} ({first.get('source_kind', 'unknown')})")
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.2)
        for suffix in ("png", "pdf"):
            path = output / (name + "." + suffix)
            fig.savefig(path, dpi=180)
            paths.append(path.name)
        plt.close(fig)
    return paths
