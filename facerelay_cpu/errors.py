class CodecError(ValueError):
    """Invalid codec input, configuration, or serialized data."""


class MediaError(RuntimeError):
    """An unavailable media dependency, device, or model asset."""
