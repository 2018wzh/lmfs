"""New synthetic diagram pairs. Diagnostics only. No teacher outputs or question banks."""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import gzip
import io
import json
import math
import random
import sys
import tarfile

from PIL import Image, ImageDraw, ImageFont

from history import HERE, ROOT, V6, digest, pixel_hash

sys.path[:0] = [str(HERE.parent), str(V6)]
from grade_budget import solve
from short_math.build import compact, execute, tokenizer, sandbox
from train_gate import Checks, pp, vd

SEED = 741927
FONTS = ("verdana.ttf", "georgia.ttf", "tahoma.ttf", "calibri.ttf",
         "trebuc.ttf", "segoeui.ttf", "consola.ttf", "arialbd.ttf")
FONT_DIR = Path("C:/Windows/Fonts")
BACKGROUND = ("#fffdf6", "#f9fcff", "#ffffff", "#fffaf4")
BLUE = ("#1c70ce", "#599cde", "#1563b0", "#73a9df", "#3682bb", "#2788e1")
INK = ("#162438", "#2d2535", "#17393f", "#20242c")
PERCENT = [(4,8), (4,10), (6,8), (8,8), (6,10), (5,12),
           (8,6), (10,4), (8,4), (4,12), (8,8), (6,8)]
ROUTE = [(4,5), (5,6), (4,6), (6,6), (5,7), (6,7),
         (4,7), (6,5), (7,5), (7,6), (4,8), (6,6)]
STACK = [(3,5), (4,5), (4,6), (5,4), (4,7), (5,6),
         (5,5), (6,4), (3,7), (4,8), (6,5), (5,7)]


@lru_cache(None)
def font(idx, size):
    return ImageFont.truetype(str(FONT_DIR / FONTS[idx % len(FONTS)]), size * 2)


def canvas(w, h, index):
    image = Image.new("RGB", (2*w, 2*h), BACKGROUND[index % len(BACKGROUND)])
    return image, ImageDraw.Draw(image)


def label(draw, point, text, face, ink, width):
    bounds = draw.textbbox(point, text, font=face, anchor="mm")
    assert bounds[2] - bounds[0] <= width
    draw.text(point, text, font=face, fill=ink, anchor="mm")
    return bounds


def png(image):
    out = io.BytesIO()
    image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS).save(out, "PNG")
    blob = out.getvalue()
    with Image.open(io.BytesIO(blob)) as check:
        assert check.mode == "RGB" and not check.info
    return blob


def angular(index, values):
    idx = index % 3
    angles = list(values)
    angles.insert(idx, 180 - sum(values))
    assert min(angles) >= 25 and sum(angles) == 180
    radius = 201 + (index * 17) % 64
    w, h = 2*radius + 96, round(1.54*radius) + 52
    image, draw = canvas(w, h, index)
    x = 2*(w//2 + (index%5 - 2)*8)
    y = 2*(radius + 30)
    ink = INK[index % 4]
    start = (-17, 9, 0, 15, -8, 6)[index % 6]
    base = start
    scale = 2*radius
    arc = round(scale * (.42 + .055*(index % 4)))
    box = x-arc, y-arc, x+arc, y+arc

    def coord(angle, length):
        t = math.radians(angle)
        return round(x + length*math.cos(t)), round(y - length*math.sin(t))

    rays = [start]
    boxes = []
    for k, value in enumerate(angles):
        end = start + value
        fill = ("#d3ecfc", "#d6efdf", "#ffdfa6")[index % 3] if k == idx else "#ede9df"
        draw.pieslice(box, start=-end, end=-start, fill=fill, outline=ink, width=3)
        txt = "x" if k == idx else f"{value}°"
        boxes.append(label(draw, coord((start + end) / 2, .739*scale), txt,
                           font(index, 24+index%5), ink, round(scale*.36)))
        rays.append(end)
        start = end
    for ray in rays:
        draw.line([(x,y), coord(ray,scale)], fill=ink, width=5)
    draw.ellipse((x-6, y-6, x+6, y+6), fill=ink)
    boxes.append(label(draw, coord(base - 90, 53), "O", font(index,19), ink, 60))
    for l, t, r, b in boxes:
        assert 0 < l < r < 2*w and 0 < t < b < 2*h
    for a,b in combinations(boxes, 2):
        assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
    # Recover the hidden span directly from the directions of the two drawn rays.
    directions = []
    for angle in rays[idx:idx+2]:
        a,b = coord(angle, scale)
        directions.append(math.degrees(math.atan2(y-b, a-x)))
    measured = round((directions[1]-directions[0]) % 360)
    return png(image), measured


def draw_grid(family, index, grid):
    h, w = len(grid), len(grid[0])
    unit = (38 + index*5 % 13) if family == "percent" else 52 + index*7 % 18
    x0, y0 = 24 + index*13 % 45, 21 + index*17 % 44
    right, bottom = 26+index*7 % 42, 24+index*11 % 47
    image, draw = canvas(x0+w*unit+right, y0+h*unit+bottom, index)
    ink = INK[index % 4]
    face = font(index + (family == "stack"), round(unit*(.43+.025*(index%3))))
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            x, y = 2*(x0+j*unit), 2*(y0+i*unit)
            fill = "#ffffff"
            if family == "percent":
                fill = BLUE[index % len(BLUE)] if v else "#ffffff"
            elif family == "route":
                if (i,j) == (0,0):
                    fill = "#d4eee8"
                elif (i,j) == (h-1,w-1):
                    fill = "#ffe9c2"
                elif index % 2 and (i+j)%2:
                    fill = "#f5f7fb"
            elif family == "stack":
                fill = ("#f8f4ec", "#e5edf8", "#edf6f0")[(i+j+index) % 3] if index%2 else "#eff6fd"
            draw.rectangle((x,y,x+2*unit,y+2*unit), fill=fill)
            if family != "percent":
                box = label(draw, (x+unit,y+unit), str(v), face, ink, round(unit*1.6))
                assert x+6 < box[0] < box[2] < x+2*unit-6
                assert y+6 < box[1] < box[3] < y+2*unit-6
    line = 3 + index%3
    for i in range(h+1):
        y = 2*(y0 + i*unit)
        draw.line((2*x0, y, 2*(x0+w*unit), y), fill=ink, width=line)
    for j in range(w+1):
        x = 2*(x0 + j*unit)
        draw.line((x, 2*y0, x, 2*(y0+h*unit)), fill=ink, width=line)
    blob = png(image)
    if family == "percent":
        with Image.open(io.BytesIO(blob)) as im:
            sampled = [[int(im.getpixel((x0+j*unit+unit//2,y0+i*unit+unit//2))[0] < 200)
                        for j in range(w)] for i in range(h)]
            assert sampled == grid
    return blob


def brute_paths(grid, largest):
    h, w = len(grid), len(grid[0])
    scored = []
    for down in combinations(range(h+w-2), h-1):
        i = j = 0
        path = [(0,0)]
        for k in range(h+w-2):
            i += k in down
            j += k not in down
            path.append((i,j))
        scored.append((sum(grid[i][j] for i,j in path), path))
    return (max if largest else min)(scored)


def pair(family, index):
    rng = random.Random(f"{SEED}/{family}/{index}")
    if family == "angular":
        a, b = rng.randint(26,31), rng.randint(65,89)
        if index % 2:
            a,b = b,a
        # The original draw for pair 5 repeated an earlier observation.
        if index == 5:
            b = 30
        change = 3 + index%5
        pairs = [(a,b), (a+change,b)]
        prompt = "Three adjacent angles at O form a straight line. What is x in degrees?"
        return prompt, pairs, -change
    if family == "percent":
        h,w = PERCENT[index]
        cells = h*w
        step = cells
        for divisor in (2,5):
            while step%divisor == 0:
                step //= divisor
        amount = rng.randrange(cells//5//step + 1, 4*cells//5//step)*step
        delta = step if index%2 == 0 else -step
        positions = rng.sample(range(cells),cells)
        pair_grids = []
        for total in (amount, amount+delta):
            filled = set(positions[:total])
            pair_grids.append([[int(i*w+j in filled) for j in range(w)] for i in range(h)])
        prompt = "Every square has the same area. What percentage of this grid is blue?"
        return prompt, pair_grids, Fraction(100*delta,cells)
    if family == "stack":
        h,w = STACK[index]
        grid = [[rng.randint(0, 13 + index%6) for _ in range(w)] for _ in range(h)]
        grid[index % h][-1] = 0
        changed = [r[:] for r in grid]
        delta = 2 + index%7
        changed[rng.randrange(h)][rng.randrange(w)] += delta
        prompt = ("In this overhead view each number gives the height of a stack of unit cubes. "
                  "Zero means an empty cell. How many cubes are there altogether?")
        return prompt, [grid, changed], delta
    h,w = ROUTE[index]
    largest = index % 2 == 0
    upper = 8 if h*w >= 36 else 19
    grid = [[rng.randint(1, upper) for _ in range(w)] for _ in range(h)]
    _, path = brute_paths(grid, largest)
    i,j = path[rng.randrange(1,len(path)-1)]
    changed = [r[:] for r in grid]
    delta = 1 if largest else -1
    changed[i][j] += delta
    op = "largest" if largest else "smallest"
    prompt = ("Start in the upper left cell. Move one cell right or down at a time to the lower right. "
              f"Including both endpoints, what is the {op} possible sum?")
    return prompt, [grid, changed], delta


def example(family, index, data):
    if family == "angular":
        blob, answer = angular(index, data)
        return blob, answer, data
    blob = draw_grid(family, index, data)
    if family == "stack":
        occupied = {(i,j,k) for i,r in enumerate(data) for j,v in enumerate(r) for k in range(v)}
        return blob, len(occupied), data
    if family == "percent":
        h,w = len(data),len(data[0])
        blank = sum(v == 0 for row in data for v in row)
        actual = 100 - Fraction(100*blank,h*w)
        assert Fraction(str(float(actual))) == actual
        return blob, float(actual), (h*w-blank,h,w)
    largest = index%2 == 0
    answer,_ = brute_paths(data, largest)
    return blob, answer, (data,largest)


def archive(public, images):
    tasks = json.dumps(public,ensure_ascii=False).encode("utf8")
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0, compresslevel=3) as zipped:
        with tarfile.open(fileobj=zipped, mode="w", format=tarfile.USTAR_FORMAT) as package:
            for name, blob in [*( (x["image"],images[x["image"]]) for x in public ),("tasks.json",tasks)]:
                info = tarfile.TarInfo(name)
                info.size = len(blob)
                package.addfile(info, io.BytesIO(blob))
    raw = output.getvalue()
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as packaged:
        assert len(packaged.getmembers()) == 97
        assert all(m.isfile() and Path(m.name).name == m.name for m in packaged)
        assert set(packaged.getnames()) == set(images) | {"tasks.json"}
        assert json.load(packaged.extractfile("tasks.json")) == public
        assert all(set(x) == {"id","image","prompt"} for x in public)
        for x in public:
            blob = packaged.extractfile(x["image"]).read()
            assert blob == images[x["image"]] and digest(blob)[:24] == x["id"]
    return raw, digest(tasks)


def build():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    history = json.loads((HERE / "history_hashes.json").read_bytes())
    assert history["unfound_training_hashes"] == 0
    for path, expected in history["manifests"].items():
        assert digest((ROOT / path).read_bytes()) == expected
    old = set(history["training_hashes"] + history["base_hashes"] + history["pixel_hashes"])
    gate, tok = Checks(), tokenizer()
    assert Path(sandbox.__file__).resolve() == HERE.parent / "runtime/harness/sandbox.py"
    public, private, images, seen, evidence = [], [], {}, set(), []
    known_angles = set()
    with sandbox.SandboxPool(1) as pool:
        for family in ("angular","percent","stack","route"):
            for index in range(12):
                prompt, samples, delta = pair(family,index)
                prompt += " Give only the number."
                answers = []
                for sample in samples:
                    if family == "angular":
                        signature = tuple(sorted(sample))
                        assert signature not in known_angles
                        known_angles.add(signature)
                    blob, answer, params = example(family,index,sample)
                    target = compact(family,params)
                    length = len(tok.encode(target,add_special_tokens=False).ids)
                    assert length <= 159, (family,index,length)
                    got = execute(pool,target)
                    assert got == Fraction(str(answer)) == Fraction(solve(prompt,json.dumps(sample)))
                    answers.append(got)
                    file_sha, rgb_sha = digest(blob), pixel_hash(blob)
                    assert rgb_sha == vd.pixel_hash(blob)
                    hashes = {file_sha, rgb_sha}
                    assert not hashes & (old | gate.im | seen)
                    seen.update(hashes)
                    rid = file_sha[:24]
                    name = rid + ".png"
                    assert name not in images
                    images[name] = blob
                    (HERE / name).write_bytes(blob)
                    group = f"transfer_diagnostic:{family}:{index}"
                    meta = dict(split="train", group_id=group, family=family, source="v6_transfer_diagnostic",
                                image_sha256=file_sha, answer=answer, diagnostic_only=True, eligible_for_training=False)
                    rec = dict(id=rid,prefix="[CALC]",prompt=pp.build_math_calc_prompt(prompt),target=target,
                               image=name,kind="math",meta=meta)
                    assert gate.admit(rec,HERE), (family,index,"train_gate")
                    private.append(rec)
                    public.append(dict(id=rid,image=name,prompt=prompt))
                    evidence.append(dict(id=rid,pixel_sha256=rgb_sha,length=length,facts=sample))
                assert answers[1] - answers[0] == delta != 0
    assert len(seen) == 192 and len(private) == len(images) == 96
    random.Random(SEED).shuffle(public)
    teacher, tasks_hash = archive(public,images)
    records = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in private).encode()
    audit = "".join(json.dumps(r)+"\n" for r in evidence).encode()
    summary = dict(scope="Diagnostic only, synthetic pairs. Do not train or mix with evaluation.",
                   seed=SEED, images=len(images), pairs=48, families=Counter(r["meta"]["family"] for r in private),
                   train_gate_pass=len(gate.ids), unique_file_and_pixel_hashes=len(seen),
                   historical_manifests=len(history["manifests"]), historical_image_rows=history["image_rows"],
                   unique_historical_images=len(history["training_hashes"]), base_files=history["original_png_count"],
                   unique_bases=len(history["base_hashes"]), unique_base_pixels=len(history["pixel_hashes"]),
                   history_collisions=0, paired_delta_ok=48, checked_rule_and_sandbox=len(private),
                   max_script_tokens=max(v["length"] for v in evidence),
                   fonts={f:digest((FONT_DIR/f).read_bytes()) for f in FONTS},
                   sha256={"tasks.json":tasks_hash,"probe_inputs.tgz":digest(teacher),
                           "records.jsonl":digest(records),"local_checks.jsonl":digest(audit),
                           "history_hashes.json":digest((HERE/"history_hashes.json").read_bytes())})
    (HERE / "records.jsonl").write_bytes(records)
    (HERE / "local_checks.jsonl").write_bytes(audit)
    (HERE / "summary.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
    (HERE / "probe_inputs.tgz").write_bytes(teacher)
    print(json.dumps(summary["sha256"]))


if __name__ == "__main__":
    build()
