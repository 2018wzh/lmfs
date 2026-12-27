from ingest_teammate_zip import *
from collections import Counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def test_drop():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "LMFS_V8_EXTRA_B02.zip"
        inbox = Path(tmp) / "pending"
        r = next(refs("riddle"))
        item = dict(
            id="tm_v8_b02_riddle_001",
            kind="riddle",
            prompt=r["input"]["prompt"],
            answer=r["final"],
            image="",
            source="smoke",
            meta={},
            group_id="smoke",
        )

        def create(extra):
            with ZipFile(path, "w") as z:
                z.writestr("README.md", "smoke")
                z.writestr("items.jsonl", dump(item))
                z.writestr(extra, "raise RuntimeError")

        create("validators/no.py")
        assert ingest(path, inbox)["staged"] == ingest(path, inbox)["staged"] == 1
        for name in ["../escape", "images/../test", "generators/file.py"]:
            create(name)
            try:
                ingest(path, inbox)
            except ValueError:
                continue
            raise AssertionError(name)


def audit(path, n):
    data = list(rows(S / path))
    assert len(data) == len({r["id"] for r in data}) == n
    assert len(set(dump(x["turns"]) for x in data)) == n
    counts = Counter()
    for a, b in zip(data[::2], data[1::2]):
        assert (
            a["first"] == "A"
            and b["first"] == "B"
            and a["target"] == b["target"]
            and a["opponent"] == b["opponent"]
        )
    for r in data:
        assert r["bank52_leakage_hits"] == 0
        for t in r["turns"]:
            assert (
                t["bank52_leakage_hits"] == 0
                and safe("object", t["prompt"])
                and safe("object", t["text"])
            )
            assert t["verdict"] in (
                ("yes", "no") if t["action"] == "ask" else ("correct", "wrong")
            )
            assert abs(sum(t["candidates"].values()) - 1) < 1e-8
            counts[t["source"]] += 1
    print(path, n, counts)


if __name__ == "__main__":
    test_drop()
    audit("object_w4.jsonl", 2016)
    audit("sim192_rank.jsonl", 192)
