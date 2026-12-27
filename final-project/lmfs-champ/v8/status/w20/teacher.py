from cast_kl import *

z = zipfile.ZipFile("jobs.zip")
start = time.monotonic()
for j in json.loads(z.read("jobs")):
    if time.monotonic() - start > 1420:
        break
    h = j["h"]
    raw = z.read(h)
    assert hashlib.sha256(raw).hexdigest() == h
    uri = (
        "data:image/"
        + ("png" if raw.startswith(b"\x89PNG") else "jpeg")
        + ";base64,"
        + base64.b64encode(raw).decode()
    )
    cast = j["kind"] == "cast"
    try:
        c = ask(
            [
                dict(type="image_url", image_url=dict(url=uri)),
                dict(type="text", text=j["p"]),
            ],
            1 if cast else 16,
            **(dict(logprobs=True, top_logprobs=20) if cast else {}),
        )
        j["answer"] = c["message"]["content"].strip()
        if cast:
            lp = {
                x["token"]: x["logprob"]
                for x in c["logprobs"]["content"][0]["top_logprobs"]
            }
            v = [lp[x] for x in "ABCDEFGHI"]
            a = [math.exp(x - max(v)) for x in v]
            j.update(logp=v, probs=[x / sum(a) for x in a])
    except Exception as e:
        j["error"] = str(e)[:80]
    j["elapsed"] = time.monotonic() - start
    with open("results", "a") as f:
        print(json.dumps(j, allow_nan=False), file=f)
