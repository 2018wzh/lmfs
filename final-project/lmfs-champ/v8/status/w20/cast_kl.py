import json, math, urllib.request, base64, zipfile, hashlib, os, time
from pathlib import Path

MODEL = "qwen4-35b-a3b"


def ask(content, cap, **opts):
    body = dict(
        model=MODEL,
        messages=[dict(role="user", content=content)],
        temperature=1 if opts else 0,
        max_tokens=cap,
        thinking_budget=0,
        chat_template_kwargs={"enable_thinking": False},
        **opts,
    )
    req = urllib.request.Request(
        os.getenv("W4_URL", "http://127.0.0.1:18080") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=120
    ) as r:
        return json.load(r)["choices"][0]


if __name__ == "__main__":
    z = zipfile.ZipFile("cast_w4.zip")
    out = Path("cast_kl.jsonl")
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    for j in json.loads(z.read("jobs")):
        if j["id"] in done:
            continue
        raw = z.read(j["image"])
        if (
            hashlib.sha256(raw).hexdigest() != j["image"]
            or j["bank52_leakage_hits"] != 0
        ):
            raise ValueError()
        uri = (
            "data:image/"
            + ("png" if raw.startswith(b"\x89PNG") else "jpeg")
            + ";base64,"
            + base64.b64encode(raw).decode()
        )
        try:
            c = ask(
                [
                    dict(type="image_url", image_url=dict(url=uri)),
                    dict(type="text", text=j["prompt"]),
                ],
                1,
                logprobs=True,
                top_logprobs=20,
            )
            top = c["logprobs"]["content"][0]["top_logprobs"]
            lp = {x["token"]: x["logprob"] for x in top}
            v = [lp[x] for x in "ABCDEFGHI"]
            a = [math.exp(x - max(v)) for x in v]
            with out.open("a") as f:
                print(
                    json.dumps(
                        dict(
                            **j,
                            model=MODEL,
                            labels="ABCDEFGHI",
                            logp=v,
                            probs=[x / sum(a) for x in a],
                        ),
                        allow_nan=False,
                    ),
                    file=f,
                )
        except Exception as e:
            print(j["id"], type(e).__name__, flush=True)
            if not isinstance(e, KeyError):
                time.sleep(2)
