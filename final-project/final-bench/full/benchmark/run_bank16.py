"""Run a frozen 16-card bank with the course practice judge in a temp copy."""
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def judge_root():
    for candidate in (ROOT, ROOT.parent):
        if (candidate / "practice").is_dir() and (candidate / "static").is_dir():
            return candidate
    fallback = ROOT.parents[1] / "outputs" / "LMFS-Benchmark" / "judge"
    if (fallback / "practice").is_dir() and (fallback / "static").is_dir():
        return fallback
    raise FileNotFoundError("expected practice/ and static/ beside this project")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    cards = json.loads((ROOT / "banks" / args.bank / "cards.json").read_text(encoding="utf-8"))
    if len(cards) != 16:
        raise SystemExit("bank must contain exactly 16 cards")
    judge = judge_root()
    with tempfile.TemporaryDirectory(prefix="lmfs-bank16-") as tmp:
        work = Path(tmp)
        for part in ("practice", "static"):
            shutil.copytree(judge / part, work / part)
        dev = work / "dev_questions"
        dev.mkdir()
        (dev / "cards.json").write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
        runtime = work / "practice" / "runtime.py"
        source = runtime.read_text(encoding="utf-8")
        start = source.index("def draw(seed, bank):")
        end = source.index("\ndef public():", start)
        replacement = '''def draw(seed, bank):
    if bank != bank_name():
        raise ValueError("只支持开发题")
    cards = json.loads((Path(__file__).resolve().parents[1] / "dev_questions/cards.json").read_text("utf8"))
    rng = random.Random(SEED)
    for start, stop in ((0,2),(2,4),(6,8),(8,10),(10,12),(12,14),(14,16)):
        cards[start:stop] = rng.sample(cards[start:stop], stop-start)
    return cards
'''.replace("SEED", str(args.seed))
        runtime.write_text(source[:start] + replacement + source[end:], encoding="utf-8")
        print(f"LMFS 16-card | {args.bank} | localhost:{args.port}", flush=True)
        return subprocess.call([sys.executable, "-X", "utf8", "-m", "practice", "--port", str(args.port)], cwd=work)

if __name__ == "__main__":
    sys.exit(main())
