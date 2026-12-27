"""One-shot inbox sweep. Only stage reviewed-format data. Never import or execute supplied code."""

from w4gate import *
import re, stat, tempfile, zipfile, shutil


def require(ok):
    if not ok:
        raise ValueError("invalid drop")


def ingest(p, inbox=S / "teammate_pending"):
    m = re.fullmatch(r"LMFS_V8_EXTRA_B(\d{2,})\.zip", p.name)
    require(
        m
        and int(m[1]) >= 2
        and p.is_file()
        and not p.is_symlink()
        and p.stat().st_size <= 256 << 20
    )
    inbox.mkdir(exist_ok=True, parents=True)
    digest = sha(p.read_bytes())
    dest = inbox / digest
    if dest.exists():
        return json.loads((dest / "audit.json").read_bytes())
    ids = set()
    signatures = set()
    for f in inbox.glob("*/audit.json"):
        audit = json.loads(f.read_bytes())
        ids.update(audit["ids"])
        signatures.update(audit["signatures"])
    with tempfile.TemporaryDirectory(dir=inbox) as tmp, zipfile.ZipFile(p) as z:
        base = Path(tmp)
        stage = base / "pending"
        stage.mkdir()
        names = set()
        require(
            len(z.infolist()) <= 5000
            and sum(i.file_size for i in z.infolist()) <= 512 << 20
        )
        for i in z.infolist():
            name = i.filename
            require(
                name.casefold() not in names
                and i.file_size <= 32 << 20
                and not i.flag_bits & 1
            )
            require(
                not stat.S_ISLNK(i.external_attr >> 16)
                and not re.search(r"[:\\\x00]", name)
            )
            require(
                all(
                    v not in ("", ".", "..") and v == v.rstrip(". ")
                    for v in name.rstrip("/").split("/")
                )
            )
            names.add(name.casefold())
        require(z.read("README.md").strip())
        records = []
        keys = []
        pending = 0
        for line in z.read("items.jsonl").decode("utf-8-sig").splitlines():
            r = json.loads(line)
            require(
                set(r)
                == set("id group_id kind prompt answer image source meta".split())
            )
            k = r["kind"]
            require(
                k in ("arc", "math", "picture", "code", "riddle", "cast")
                and isinstance(r["meta"], dict)
            )
            require(
                all(
                    isinstance(r[x], str) and r[x].strip()
                    for x in ["source", "id", "group_id"]
                )
            )
            require(
                r["id"] not in ids
                and isinstance(r["prompt"], str)
                and isinstance(r["image"], str)
            )
            ids.add(r["id"])
            img = r["image"]
            if img:
                require(re.fullmatch(r"images/[^/]+\.(png|jpe?g)", img, re.I))
                raw = z.read(img)
                if k == "cast":
                    require(sha(raw) == r["meta"]["source_image_hash"])
                img = sha(raw) + Path(img).suffix.lower()
                (base / img).write_bytes(raw)
            if k == "cast":
                require(img)
                pending += 1
                continue
            require(safe(k, r["prompt"], r["answer"], img, base))
            sig = sha(dump([k, "".join(r["prompt"].split()), img]).encode())
            require(sig not in signatures)
            signatures.add(sig)
            keys.append(sig)
            if img:
                shutil.copyfile(base / img, stage / img)
            records.append(dict(**{**r, "image": img}, bank52_leakage_hits=0))
        require(records or pending)
        audit = dict(
            archive=digest,
            ids=[r["id"] for r in records],
            signatures=keys,
            staged=len(records),
            cast_rights_pending=pending,
            bank52_leakage_hits=0,
            training_approved=False,
        )
        (stage / "items.jsonl").write_text(
            "".join(dump(r) + "\n" for r in records), encoding="utf8"
        )
        (stage / "audit.json").write_text(dump(audit), encoding="utf8")
        stage.rename(dest)
        return audit


if __name__ == "__main__":
    failed = False
    for p in (
        map(Path, sys.argv[1:])
        if sys.argv[1:]
        else sorted(V.parents[1].glob("LMFS_V8_EXTRA_B*.zip"))
    ):
        if p.name == "LMFS_V8_EXTRA_B01.zip":
            continue
        try:
            a = ingest(p)
            print(a["archive"], a["staged"], a["cast_rights_pending"])
        except Exception as e:
            failed = True
            print("rejected", type(e).__name__)
    sys.exit(int(failed))
