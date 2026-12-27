"""16-card bank loader for the local compatibility evaluator."""
import json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1].parent
BANKS = ROOT / "banks"
ORDER = ["arc","arc","picture","picture","poem","poem","riddle","riddle","math","math","code","code","cast","cast","object","object"]

def banks():
    return sorted(p.name for p in BANKS.iterdir() if p.is_dir() and (p / "cards.json").is_file())

def load(name):
    if name == "official": raise ValueError("16卡评测器不支持18卡 official 开发池，请使用本地冻结题库")
    if name not in banks(): raise ValueError("未知16卡题库 " + name)
    raw = (BANKS / name / "cards.json").read_bytes()
    return json.loads(raw.decode("utf-8-sig"))
