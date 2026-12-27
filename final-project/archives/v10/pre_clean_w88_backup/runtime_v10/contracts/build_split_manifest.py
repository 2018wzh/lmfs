import hashlib,json
from pathlib import Path
def read_cards(path: Path, digest: str | None = None):
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen source SHA256 mismatch: {path.name} in {path.parent.name}")
    return json.loads(raw)


