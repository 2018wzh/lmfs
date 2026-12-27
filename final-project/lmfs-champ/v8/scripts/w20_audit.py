from w20 import *
import tarfile

names = ["cast_multimask_v2.jsonl", "cast_kl_v2.jsonl", "picture_exact_v2.jsonl"]
manifest = json.loads((D / "manifest.json").read_bytes())
manifest["files"] = [r for r in manifest["files"] if r["file"] not in names]
assets = {}
for name in names:
    path = D / name
    a = list(rows(path))
    audit = check_file_leakage(name, a, idx)
    assert audit["bank52_leakage_hits"] == 0
    for x in a:
        f = x["image"]
        assert x["bank52_leakage_hits"] == 0
        if f not in assets:
            assets[f] = sha((D / f).read_bytes())
        assert assets[f] == x["image_sha256"]
        if x["kind"] == "cast":
            assert (
                x["prompt"]
                .split("候选名单：\n")[1]
                .splitlines()[abc.index(x["target"])]
                == x["target"] + " " + x["meta"]["character"]
            )
    audit.update(sha256=sha(path.read_bytes()), verified_cases=len(a))
    manifest["files"].append(audit)
    print(
        name,
        len(a),
        audit["unique_images"],
        Counter(len(x["meta"].get("visible_cells", [])) for x in a),
        Counter(x["meta"].get("confidence") for x in a),
        flush=True,
    )
manifest["w20"] = {
    "checks": "w4gate.safe (pinned bank52 + frozen image and prompt scan) and check_file_leakage. Source verified labels. Image paths relative to manifest.",
    "image_count": len(assets),
    "model": "qwen4-35b-a3b",
    "picture_requests": 400,
    "vision_workers": 1,
}
manifest["bank52_leakage_hits"] = sum(
    r["bank52_leakage_hits"] for r in manifest["files"]
)
assert not manifest["bank52_leakage_hits"]
(D / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode())
sums = {r["file"]: r["sha256"] for r in manifest["files"]}
sums["manifest.json"] = sha((D / "manifest.json").read_bytes())
assert all(sha((D / n).read_bytes()) == v for n, v in sums.items())
(D / "SHA256SUMS").write_bytes(
    "".join(f"{h}  {n}\n" for n, h in sorted((sums | assets).items())).encode()
)
with tarfile.open(W / "bundle.tar", "w", format=tarfile.GNU_FORMAT) as tar:
    for n in [*names, *assets, "manifest.json", "SHA256SUMS"]:
        tar.add(D / n, arcname=n)
print(sha((W / "bundle.tar").read_bytes()), len(assets))
