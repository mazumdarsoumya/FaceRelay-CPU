from facerelay_cpu.errors import CodecError


def byte_rates(byte_count: int, frames: int, duration_s: float) -> dict[str, float | int]:
    if byte_count < 0 or frames <= 0 or duration_s <= 0:
        raise CodecError("Bitrate requires actual nonnegative bytes and positive frames/duration.")
    return {"bytes": byte_count, "bits_per_frame": byte_count * 8 / frames,
            "bits_per_second": byte_count * 8 / duration_s,
            "kbps": byte_count * 8 / duration_s / 1000}
