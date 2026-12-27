from pathlib import Path
import sys, json, hashlib

V = Path(__file__).resolve().parents[1]
D = V / "data_prep"
T = D / "releases/v8ready/train"
S = V / "status"
sys.path[:0] = [str(V.parent), str(D)]
from train.build_v4_dataset import exclusions, hit
from audit.frozen import scan


def sha(b):
    return hashlib.sha256(b).hexdigest()


b = (V.parent / "datasets/v4_raw/bank52_exclusion_hashes.json").read_bytes()
if sha(b) != "001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa":
    raise ValueError("index")
idx = exclusions(json.loads(b))


def safe(k, p, a="", img="", root=T):
    r = dict(kind=k, prompt=p, target=str(a), image=img)
    return not hit(r, idx) and (k == "object" or not scan(r, root))


def rows(p):
    with p.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def refs(k):
    for p in sorted((T / "reference").glob(k + "-*.jsonl")):
        for r in rows(p):
            if r["kind"] != k or r["input"]["kind"] != k:
                raise ValueError(k)
            yield r


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))
