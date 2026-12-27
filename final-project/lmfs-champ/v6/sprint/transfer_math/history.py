"""Fingerprint only training manifests and their original image directories."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from PIL import Image
import io
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V6 = ROOT / "v6"


def digest(blob):
    return sha256(blob).hexdigest()


def pixel_hash(blob):
    with Image.open(io.BytesIO(blob)) as image:
        rgb = image.convert("RGB")
        return digest(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes())


def historical():
    manifests = [ROOT / "v5" / path for path in ("train.jsonl", "geometry/train.jsonl", "s1/train.jsonl")]
    manifests += [V6 / "diagrams/records.jsonl", V6 / "math_verified.jsonl",
                  *sorted((V6 / "pools").glob("*/train.jsonl"))]
    base_roots = [ROOT / "datasets/v4_raw/images", ROOT / "v5/geometry/images",
                  ROOT / "v5/s1/images", V6 / "diagrams", V6 / "source_aot",
                  V6 / "contrast_aot", *sorted((V6 / "pools").glob("*/images"))]
    rows, hashes, count = {}, set(), 0
    for manifest in manifests:
        raw = manifest.read_bytes()
        rows[manifest.relative_to(ROOT).as_posix()] = digest(raw)
        for line in raw.splitlines():
            rec = json.loads(line)
            if not rec.get("image"):
                continue
            assert rec["meta"].get("split", "train") == "train"
            hashes.add(rec["meta"]["image_sha256"])
            count += 1
    files = [file for folder in base_roots for file in sorted(folder.rglob("*.png"))]

    def take(file):
        content = file.read_bytes()
        return digest(content), pixel_hash(content)

    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = set(pool.map(take, files))
    original, pixels = map(set, zip(*checks))
    return dict(manifests=rows, image_rows=count, training_hashes=sorted(hashes),
                original_png_count=len(files), base_hashes=sorted(original),
                pixel_hashes=sorted(pixels), unfound_training_hashes=len(hashes - original))


if __name__ == "__main__":
    data = historical()
    (HERE / "history_hashes.json").write_bytes(json.dumps(data, sort_keys=True).encode())
    print({k: len(v) if isinstance(v, (list, dict)) else v for k, v in data.items()})
