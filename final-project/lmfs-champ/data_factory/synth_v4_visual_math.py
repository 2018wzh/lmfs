"""V4 Deterministic Visual Math Diagram Factory + Vision [CALC] Verification.

Generates 500 crisp, 2x supersampled PNG diagrams across 12 LMFS Dev-aligned archetypes
using pure Pillow + wqy-zenhei.ttc, saves deterministic spec JSON (with PNG SHA256),
and runs sequential vision [CALC] verification (STRICTLY MAX_WORKERS=1) against
qwen4-35b-a3b on RTX3090x2.

Keeps ONLY diagrams where the generated [CALC] Python script executes cleanly
in an isolated sandbox AND its numeric result matches programmatic `ans` (<= 1e-4).
For each verified diagram, emits 3 exact contract rows: [MATH], [CALC], [CHOICE].
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None  # type: ignore

FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：（）()\[\]{}\"'“”‘’《》〈〉【】·…—\-_.,!?;:/\\|]+")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

# 2x supersampled canvas: draw at 1280x960, save at 640x480
W2, H2 = 1280, 960
W1, H1 = 640, 480

COLORS = {
    "bg": (255, 255, 255),
    "ink": (20, 24, 31),
    "muted": (105, 115, 130),
    "grid": (218, 224, 232),
    "blue": (37, 99, 235),
    "blue_fill": (191, 219, 254),
    "red": (220, 38, 38),
    "red_fill": (254, 202, 202),
    "green": (22, 163, 74),
    "green_fill": (187, 247, 208),
    "amber": (217, 119, 6),
    "amber_fill": (253, 230, 138),
    "purple": (124, 58, 237),
    "gray_fill": (176, 190, 208),
    "dark_fill": (100, 116, 139),
}

PYTHAG_TRIPLES = [
    (3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (7, 24, 25),
    (9, 12, 15), (9, 40, 41), (12, 16, 20), (15, 20, 25), (10, 24, 26),
    (12, 35, 37), (16, 30, 34), (20, 21, 29), (18, 24, 30), (24, 32, 40),
]

ARCHETYPES = [
    "right_triangle_pythagoras",
    "triangle_angle",
    "lines_angles",
    "nested_rect_shaded",
    "concentric_ring_area",
    "circle_angles",
    "polyomino_grid",
    "colored_arrows_count",
    "coord_plane",
    "open_box_volume",
    "clock_angle",
    "shaded_inside_rect",
]


def _font(size: int) -> Any:
    return ImageFont.truetype(FONT_PATH, size)


def _new_canvas() -> tuple[Any, Any]:
    img = Image.new("RGB", (W2, H2), COLORS["bg"])
    draw = ImageDraw.Draw(img)
    return img, draw


def _save_canvas(img: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    small = img.resize((W1, H1), Image.Resampling.LANCZOS)
    small.save(out_path, format="PNG", optimize=True)
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def _text_center(draw: Any, xy: tuple[float, float], text: str, font: Any, fill: tuple[int, int, int] = COLORS["ink"], pad: int = 0) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = xy[0] - tw / 2 - bbox[0]
    y = xy[1] - th / 2 - bbox[1]
    if pad > 0:
        draw.rectangle([x + bbox[0] - pad, y + bbox[1] - pad, x + bbox[2] + pad, y + bbox[3] + pad], fill=COLORS["bg"])
    draw.text((x, y), text, font=font, fill=fill)


def _draw_right_angle(draw: Any, corner: tuple[float, float], u: tuple[float, float], v: tuple[float, float], sz: float = 34, color: tuple[int, int, int] = COLORS["ink"]) -> None:
    p1 = (corner[0] + u[0] * sz, corner[1] + u[1] * sz)
    p2 = (corner[0] + u[0] * sz + v[0] * sz, corner[1] + u[1] * sz + v[1] * sz)
    p3 = (corner[0] + v[0] * sz, corner[1] + v[1] * sz)
    draw.line([p1, p2, p3], fill=color, width=5)


def _draw_angle_arc(draw: Any, center: tuple[float, float], r: float, a_start_deg: float, a_end_deg: float, color: tuple[int, int, int] = COLORS["red"], width: int = 6) -> None:
    # PIL arc uses clockwise degrees from +x axis (since y points down)
    bbox = [center[0] - r, center[1] - r, center[0] + r, center[1] + r]
    draw.arc(bbox, start=a_start_deg, end=a_end_deg, fill=color, width=width)


def _fmt_num(val: float | int) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _make_options(ans: float | int, rng: random.Random, is_angle: bool = False) -> tuple[list[str], str]:
    ans_str = _fmt_num(ans)
    vals: set[str] = {ans_str}
    is_int = abs(ans - round(ans)) < 1e-6
    tries = 0
    while len(vals) < 4 and tries < 200:
        tries += 1
        if is_int:
            ai = int(round(ans))
            if is_angle:
                delta = rng.choice([-30, -25, -20, -15, -12, -10, -8, -5, 5, 8, 10, 12, 15, 20, 25, 30])
                cand = ai + delta
                if 1 <= cand <= 180:
                    vals.add(str(cand))
            else:
                step = max(1, int(round(abs(ai) * rng.choice([0.1, 0.15, 0.2, 0.25, 0.3]))))
                delta = rng.choice([-step * 2, -step, -3, -2, -1, 1, 2, 3, step, step * 2])
                cand = ai + delta
                if cand > 0:
                    vals.add(str(cand))
        else:
            delta = rng.choice([-2.5, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.5])
            cand = round(float(ans) + delta, 2)
            if cand > 0:
                vals.add(_fmt_num(cand))
    opts = list(vals)
    rng.shuffle(opts)
    letters = ["A", "B", "C", "D"]
    correct_letter = letters[opts.index(ans_str)]
    return opts, correct_letter


def _build_raw_prompt_with_options(question: str, options: list[str]) -> str:
    letters = ["A", "B", "C", "D"]
    opt_line = "  ".join(f"{l}. {v}" for l, v in zip(letters, options))
    return f"{question}\n选项：{opt_line}"


# ---------------------------------------------------------------------------
# 12 Deterministic Archetype Renderers
# ---------------------------------------------------------------------------

def render_archetype(archetype: str, rng: random.Random, out_path: Path) -> dict[str, Any]:
    img, draw = _new_canvas()
    f_lg = _font(44)
    f_md = _font(36)
    f_sm = _font(30)
    is_angle = False

    if archetype == "right_triangle_pythagoras":
        a, b, c = rng.choice(PYTHAG_TRIPLES)
        if rng.random() < 0.5:
            a, b = b, a
        mode = rng.choice(["hyp", "leg_a", "leg_b"])
        orient = rng.choice([0, 1, 2, 3])
        # Build right triangle with right angle at C
        max_leg = max(a, b)
        scale = 480.0 / max_leg
        pa, pb = a * scale, b * scale
        cx, cy = W2 / 2, H2 / 2 + 40
        if orient == 0:
            C = (cx - pa / 2, cy + pb / 2)
            A = (C[0] + pa, C[1])
            B = (C[0], C[1] - pb)
            u, v = (1, 0), (0, -1)
        elif orient == 1:
            C = (cx + pa / 2, cy + pb / 2)
            A = (C[0] - pa, C[1])
            B = (C[0], C[1] - pb)
            u, v = (-1, 0), (0, -1)
        elif orient == 2:
            C = (cx - pa / 2, cy - pb / 2)
            A = (C[0] + pa, C[1])
            B = (C[0], C[1] + pb)
            u, v = (1, 0), (0, 1)
        else:
            C = (cx + pa / 2, cy - pb / 2)
            A = (C[0] - pa, C[1])
            B = (C[0], C[1] + pb)
            u, v = (-1, 0), (0, 1)
        # Re-center triangle nicely
        mx = (A[0] + B[0] + C[0]) / 3
        my = (A[1] + B[1] + C[1]) / 3
        dx, dy = W2 / 2 - mx, H2 / 2 - my
        A, B, C = (A[0] + dx, A[1] + dy), (B[0] + dx, B[1] + dy), (C[0] + dx, C[1] + dy)
        draw.polygon([A, B, C], fill=COLORS["blue_fill"], outline=COLORS["ink"])
        draw.line([A, B, C, A], fill=COLORS["ink"], width=7)
        _draw_right_angle(draw, C, u, v, sz=38)

        lbl_a = "x" if mode == "leg_a" else str(a)
        lbl_b = "x" if mode == "leg_b" else str(b)
        lbl_c = "x" if mode == "hyp" else str(c)
        ans = float(c if mode == "hyp" else (a if mode == "leg_a" else b))

        # Place labels slightly outside each side
        mid_ca = ((C[0] + A[0]) / 2, (C[1] + A[1]) / 2 - v[1] * 48)
        mid_cb = ((C[0] + B[0]) / 2 - u[0] * 54, (C[1] + B[1]) / 2)
        mid_ab = ((A[0] + B[0]) / 2 + u[0] * 52, (A[1] + B[1]) / 2 + v[1] * 44)
        _text_center(draw, mid_ca, lbl_a, f_lg, COLORS["red"] if lbl_a == "x" else COLORS["ink"], pad=6)
        _text_center(draw, mid_cb, lbl_b, f_lg, COLORS["red"] if lbl_b == "x" else COLORS["ink"], pad=6)
        _text_center(draw, mid_ab, lbl_c, f_lg, COLORS["red"] if lbl_c == "x" else COLORS["ink"], pad=6)
        q = "如图是一个直角三角形，求图中 x 的值。只输出数字。"
        params = {"a": a, "b": b, "c": c, "mode": mode, "orient": orient}

    elif archetype == "triangle_angle":
        sub = rng.choice(["interior", "isosceles", "exterior"])
        is_angle = True
        p1, p2 = (260, 720), (1020, 720)
        if sub == "interior":
            a1 = rng.randint(32, 75)
            a2 = rng.randint(32, 75)
            x = 180 - a1 - a2
            p3 = (rng.randint(460, 820), rng.randint(190, 310))
            draw.polygon([p1, p2, p3], fill=COLORS["green_fill"], outline=COLORS["ink"])
            draw.line([p1, p2, p3, p1], fill=COLORS["ink"], width=7)
            _text_center(draw, (p1[0] + 100, p1[1] - 42), f"{a1}°", f_md, COLORS["ink"])
            _text_center(draw, (p2[0] - 105, p2[1] - 42), f"{a2}°", f_md, COLORS["ink"])
            _text_center(draw, (p3[0], p3[1] + 92), "x°", f_lg, COLORS["red"])
            ans = float(x)
            q = "如图，在三角形中已知两个内角，求顶角 x 的度数。只输出数字。"
            params = {"sub": sub, "a1": a1, "a2": a2}
        elif sub == "isosceles":
            base = rng.randint(35, 75)
            apex = 180 - 2 * base
            p3 = (640, 210)
            draw.polygon([p1, p2, p3], fill=COLORS["amber_fill"], outline=COLORS["ink"])
            draw.line([p1, p2, p3, p1], fill=COLORS["ink"], width=7)
            # tick marks on equal sides
            for s, e in [(p1, p3), (p2, p3)]:
                mx, my = (s[0] + e[0]) / 2, (s[1] + e[1]) / 2
                draw.line([(mx - 14, my - 10), (mx + 14, my + 10)], fill=COLORS["blue"], width=7)
            if rng.random() < 0.5:
                _text_center(draw, (p1[0] + 105, p1[1] - 42), f"{base}°", f_md, COLORS["ink"])
                _text_center(draw, (p3[0], p3[1] + 95), "x°", f_lg, COLORS["red"])
                ans = float(apex)
                q = "如图是一个等腰三角形（带短划线的两边相等），已知一个底角，求顶角 x 的度数。只输出数字。"
            else:
                _text_center(draw, (p3[0], p3[1] + 95), f"{apex}°", f_md, COLORS["ink"])
                _text_center(draw, (p1[0] + 105, p1[1] - 42), "x°", f_lg, COLORS["red"])
                ans = float(base)
                q = "如图是一个等腰三角形（带短划线的两边相等），已知顶角，求底角 x 的度数。只输出数字。"
            params = {"sub": sub, "base": base, "apex": apex}
        else:
            p1, p2, p3 = (220, 700), (780, 700), (620, 240)
            a1 = rng.randint(35, 70)
            a3 = rng.randint(40, 80)
            ext = a1 + a3
            draw.polygon([p1, p2, p3], fill=COLORS["blue_fill"], outline=COLORS["ink"])
            draw.line([p1, p2, (1120, 700)], fill=COLORS["ink"], width=7)
            draw.line([p2, p3, p1], fill=COLORS["ink"], width=7)
            _draw_angle_arc(draw, p2, 85, 290, 360, COLORS["red"], 6)
            _text_center(draw, (p1[0] + 115, p1[1] - 44), f"{a1}°", f_md, COLORS["ink"])
            _text_center(draw, (p3[0] - 8, p3[1] + 110), f"{a3}°", f_md, COLORS["ink"])
            _text_center(draw, (p2[0] + 115, p2[1] - 48), "x°", f_lg, COLORS["red"])
            ans = float(ext)
            q = "如图，三角形的一条边向右延长，已知两个不相邻内角，求外角 x 的度数。只输出数字。"
            params = {"sub": sub, "a1": a1, "a3": a3}

    elif archetype == "lines_angles":
        sub = rng.choice(["straight", "right_vertex", "parallel"])
        is_angle = True
        if sub == "straight":
            a = rng.randint(32, 145)
            x = 180 - a
            cx, cy = 640, 620
            draw.line([(160, cy), (1120, cy)], fill=COLORS["ink"], width=8)
            rad = math.radians(a)
            ex, ey = cx + 420 * math.cos(rad), cy - 420 * math.sin(rad)
            draw.line([(cx, cy), (ex, ey)], fill=COLORS["blue"], width=8)
            _draw_angle_arc(draw, (cx, cy), 100, -a, 0, COLORS["ink"], 6)
            _draw_angle_arc(draw, (cx, cy), 120, -180, -a, COLORS["red"], 6)
            _text_center(draw, (cx + 150, cy - 60), f"{a}°", f_md, COLORS["ink"], pad=6)
            _text_center(draw, (cx - 155, cy - 65), "x°", f_lg, COLORS["red"], pad=6)
            ans = float(x)
            q = "如图，一条射线立在直线上形成互补角，求 x 的度数。只输出数字。"
            params = {"sub": sub, "a": a}
        elif sub == "right_vertex":
            a = rng.randint(18, 72)
            x = 90 - a
            cx, cy = 360, 720
            draw.line([(cx, cy), (1020, cy)], fill=COLORS["ink"], width=8)
            draw.line([(cx, cy), (cx, 180)], fill=COLORS["ink"], width=8)
            _draw_right_angle(draw, (cx, cy), (1, 0), (0, -1), sz=48)
            rad = math.radians(a)
            draw.line([(cx, cy), (cx + 520 * math.cos(rad), cy - 520 * math.sin(rad))], fill=COLORS["blue"], width=8)
            _text_center(draw, (cx + 210, cy - 55), f"{a}°", f_md, COLORS["ink"], pad=6)
            _text_center(draw, (cx + 75, cy - 220), "x°", f_lg, COLORS["red"], pad=6)
            ans = float(x)
            q = "如图，两垂直射线构成直角，中间被一条射线分成两个角，求 x 的度数。只输出数字。"
            params = {"sub": sub, "a": a}
        else:
            a = rng.randint(42, 132)
            same_side = rng.random() < 0.5
            x = 180 - a if same_side else a
            y1, y2 = 340, 640
            draw.line([(160, y1), (1120, y1)], fill=COLORS["ink"], width=8)
            draw.line([(160, y2), (1120, y2)], fill=COLORS["ink"], width=8)
            # parallel chevrons
            for yy in (y1, y2):
                draw.line([(240, yy - 16), (264, yy), (240, yy + 16)], fill=COLORS["blue"], width=6)
            draw.line([(460, 140), (820, 820)], fill=COLORS["blue"], width=8)
            # intersection points roughly x1=565, x2=725
            _text_center(draw, (648, y1 + 48), f"{a}°", f_md, COLORS["ink"], pad=6)
            if same_side:
                _text_center(draw, (780, y2 - 50), "x°", f_lg, COLORS["red"], pad=6)
                q = "如图，两条水平直线平行，被一条斜线所截，求同旁内角 x 的度数。只输出数字。"
            else:
                _text_center(draw, (615, y2 - 50), "x°", f_lg, COLORS["red"], pad=6)
                q = "如图，两条水平直线平行，被一条斜线所截，求内错角 x 的度数。只输出数字。"
            ans = float(x)
            params = {"sub": sub, "a": a, "same_side": same_side}

    elif archetype == "nested_rect_shaded":
        ow = rng.randint(10, 22)
        oh = rng.randint(8, 18)
        iw = rng.randint(3, ow - 3)
        ih = rng.randint(3, oh - 3)
        ans = float(ow * oh - iw * ih)
        bx, by = 760, 520
        ox0, oy0 = (W2 - bx) // 2, (H2 - by) // 2
        draw.rectangle([ox0, oy0, ox0 + bx, oy0 + by], fill=COLORS["blue_fill"], outline=COLORS["ink"], width=7)
        ibw = int(bx * iw / ow)
        ibh = int(by * ih / oh)
        ix0, iy0 = ox0 + (bx - ibw) // 2, oy0 + (by - ibh) // 2
        draw.rectangle([ix0, iy0, ix0 + ibw, iy0 + ibh], fill=COLORS["bg"], outline=COLORS["ink"], width=6)
        _text_center(draw, (W2 / 2, oy0 - 44), f"{ow}", f_lg, COLORS["ink"])
        _text_center(draw, (ox0 - 52, W2 * 0 + H2 / 2), f"{oh}", f_lg, COLORS["ink"])
        _text_center(draw, (ix0 + ibw / 2, iy0 + 34), f"{iw}", f_md, COLORS["red"])
        _text_center(draw, (ix0 + ibw / 2, iy0 + ibh / 2 + 12), f"内部 {iw}×{ih}", f_sm, COLORS["muted"])
        q = "如图，大长方形内部挖去一个小长方形，求蓝色阴影区域的面积。只输出数字。"
        params = {"ow": ow, "oh": oh, "iw": iw, "ih": ih}

    elif archetype == "concentric_ring_area":
        R = rng.randint(5, 15)
        r = rng.randint(2, R - 2)
        ans = float(R * R - r * r)
        cx, cy = W2 / 2, H2 / 2
        pr = 320
        ir = int(pr * r / R)
        draw.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=COLORS["amber_fill"], outline=COLORS["ink"], width=7)
        draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill=COLORS["bg"], outline=COLORS["ink"], width=6)
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=COLORS["ink"])
        draw.line([(cx, cy), (cx + pr, cy)], fill=COLORS["blue"], width=6)
        draw.line([(cx, cy), (cx, cy - ir)], fill=COLORS["red"], width=6)
        _text_center(draw, (cx + pr / 2 + 25, cy + 40), f"R = {R}", f_md, COLORS["blue"], pad=5)
        _text_center(draw, (cx + 75, cy - ir / 2), f"r = {r}", f_md, COLORS["red"], pad=5)
        q = "如图是一个同心圆环，外圆半径为 R，内圆半径为 r。求圆环阴影面积除以 π 的值。只输出数字。"
        params = {"R": R, "r": r}

    elif archetype == "circle_angles":
        is_angle = True
        sub = rng.choice(["central_inscribed", "inscribed_from_central", "tangent_chord"])
        cx, cy, rad = W2 / 2, H2 / 2 + 20, 310
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=COLORS["bg"], outline=COLORS["ink"], width=7)
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=COLORS["ink"])
        if sub in ("central_inscribed", "inscribed_from_central"):
            inscribed = rng.randint(25, 68)
            central = 2 * inscribed
            # Place A, B symmetric on bottom, P on top
            ang_a = math.radians(180 - central / 2)
            ang_b = math.radians(central / 2)
            A = (cx - rad * math.cos(ang_b), cy + rad * math.sin(ang_b))
            B = (cx + rad * math.cos(ang_b), cy + rad * math.sin(ang_b))
            # Actually ensure angle AOB = central at bottom
            a_deg = 90 + central / 2
            b_deg = 90 - central / 2
            A = (cx + rad * math.cos(math.radians(a_deg)), cy + rad * math.sin(math.radians(a_deg)))
            B = (cx + rad * math.cos(math.radians(b_deg)), cy + rad * math.sin(math.radians(b_deg)))
            P = (cx + rad * math.cos(math.radians(-105)), cy + rad * math.sin(math.radians(-105)))
            draw.line([A, (cx, cy), B], fill=COLORS["blue"], width=7)
            draw.line([A, P, B], fill=COLORS["ink"], width=6)
            _text_center(draw, (cx - 28, cy - 10), "O", f_sm, COLORS["muted"])
            if sub == "central_inscribed":
                _text_center(draw, (cx, cy + 92), f"{central}°", f_md, COLORS["blue"], pad=4)
                _text_center(draw, (P[0] + 10, P[1] + 85), "x°", f_lg, COLORS["red"], pad=4)
                ans = float(inscribed)
                q = "如图，O 为圆心，已知圆心角 ∠AOB 的度数，求同弧所对圆周角 x 的度数。只输出数字。"
            else:
                _text_center(draw, (cx, cy + 92), "x°", f_lg, COLORS["red"], pad=4)
                _text_center(draw, (P[0] + 10, P[1] + 85), f"{inscribed}°", f_md, COLORS["ink"], pad=4)
                ans = float(central)
                q = "如图，O 为圆心，已知圆周角 ∠APB 的度数，求同弧所对圆心角 ∠AOB = x 的度数。只输出数字。"
            params = {"sub": sub, "inscribed": inscribed, "central": central}
        else:
            ang = rng.randint(32, 74)
            # Tangent at bottom point T
            T = (cx, cy + rad)
            draw.line([(cx - 380, T[1]), (cx + 380, T[1])], fill=COLORS["blue"], width=7)
            draw.line([(cx, cy), T], fill=COLORS["muted"], width=5)
            _draw_right_angle(draw, T, (1, 0), (0, -1), sz=28, color=COLORS["muted"])
            # Chord TQ making angle `ang` with tangent
            Q = (cx + rad * math.sin(math.radians(2 * ang)), cy + rad * math.cos(math.radians(2 * ang)))
            draw.line([T, Q], fill=COLORS["ink"], width=7)
            draw.line([(cx, cy), Q], fill=COLORS["ink"], width=5)
            _text_center(draw, (T[0] + 135, T[1] - 32), f"{ang}°", f_md, COLORS["ink"], pad=4)
            _text_center(draw, (cx + 40, cy + 95), "x°", f_lg, COLORS["red"], pad=4)
            ans = float(2 * ang)
            q = "如图，底部蓝线是圆在点 T 处的切线，已知弦切角为图中度数，求圆心角 ∠TOQ = x 的度数。只输出数字。"
            params = {"sub": sub, "ang": ang}

    elif archetype == "polyomino_grid":
        rows, cols = 6, 7
        target_cells = rng.randint(6, 13)
        # grow a connected polyomino
        r0, c0 = rng.randint(1, 3), rng.randint(1, 4)
        cells = {(r0, c0)}
        while len(cells) < target_cells:
            cr, cc = rng.choice(list(cells))
            dr, dc = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                cells.add((nr, nc))
        # compute perimeter
        perim = 0
        for r, c in cells:
            for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                if (r + dr, c + dc) not in cells:
                    perim += 1
        ask = rng.choice(["perimeter", "area"])
        ans = float(perim if ask == "perimeter" else len(cells))
        cell_px = 112
        gx0 = (W2 - cols * cell_px) // 2
        gy0 = (H2 - rows * cell_px) // 2 + 20
        for r in range(rows):
            for c in range(cols):
                x0, y0 = gx0 + c * cell_px, gy0 + r * cell_px
                fill = COLORS["blue_fill"] if (r, c) in cells else COLORS["bg"]
                draw.rectangle([x0, y0, x0 + cell_px, y0 + cell_px], fill=fill, outline=COLORS["grid"], width=4)
        for r, c in cells:
            x0, y0 = gx0 + c * cell_px, gy0 + r * cell_px
            if (r - 1, c) not in cells:
                draw.line([(x0, y0), (x0 + cell_px, y0)], fill=COLORS["blue"], width=7)
            if (r + 1, c) not in cells:
                draw.line([(x0, y0 + cell_px), (x0 + cell_px, y0 + cell_px)], fill=COLORS["blue"], width=7)
            if (r, c - 1) not in cells:
                draw.line([(x0, y0), (x0, y0 + cell_px)], fill=COLORS["blue"], width=7)
            if (r, c + 1) not in cells:
                draw.line([(x0 + cell_px, y0), (x0 + cell_px, y0 + cell_px)], fill=COLORS["blue"], width=7)
        _text_center(draw, (W2 / 2, 72), "每个小方格边长为 1", f_md, COLORS["muted"])
        if ask == "perimeter":
            q = "图中每个小方格的边长为 1。求蓝色阴影图形的周长。只输出数字。"
        else:
            q = "图中每个小方格的面积为 1。求蓝色阴影图形的面积。只输出数字。"
        params = {"ask": ask, "area": len(cells), "perimeter": perim, "cells": sorted(cells)}

    elif archetype == "colored_arrows_count":
        color_opts = [("blue", "蓝色", COLORS["blue"]), ("red", "红色", COLORS["red"]), ("green", "绿色", COLORS["green"])]
        dir_opts = [("right", "向右"), ("left", "向左"), ("up", "向上"), ("down", "向下")]
        t_ckey, t_cname, _ = rng.choice(color_opts)
        t_dkey, t_dname = rng.choice(dir_opts)
        g_rows, g_cols = 4, 5
        items = []
        count = 0
        for r in range(g_rows):
            for c in range(g_cols):
                if rng.random() < 0.85:
                    ckey, cname, crgb = rng.choice(color_opts)
                    dkey, dname = rng.choice(dir_opts)
                    if ckey == t_ckey and dkey == t_dkey:
                        count += 1
                    items.append((r, c, ckey, dkey, crgb))
        if count == 0:
            # force at least 2 target arrows
            t_rgb = dict((k, v) for k, _, v in color_opts)[t_ckey]
            for idx in rng.sample(range(len(items)), min(2, len(items))):
                r, c, _, _, _ = items[idx]
                items[idx] = (r, c, t_ckey, t_dkey, t_rgb)
            count = sum(1 for _, _, ck, dk, _ in items if ck == t_ckey and dk == t_dkey)
        ans = float(count)
        step_x, step_y = 200, 175
        ox, oy = (W2 - (g_cols - 1) * step_x) // 2, (H2 - (g_rows - 1) * step_y) // 2
        for r, c, _, dkey, crgb in items:
            cx, cy = ox + c * step_x, oy + r * step_y
            s = 46
            if dkey == "right":
                pts = [(cx - s, cy - 18), (cx + 8, cy - 18), (cx + 8, cy - 38), (cx + s, cy), (cx + 8, cy + 38), (cx + 8, cy + 18), (cx - s, cy + 18)]
            elif dkey == "left":
                pts = [(cx + s, cy - 18), (cx - 8, cy - 18), (cx - 8, cy - 38), (cx - s, cy), (cx - 8, cy + 38), (cx - 8, cy + 18), (cx + s, cy + 18)]
            elif dkey == "up":
                pts = [(cx - 18, cy + s), (cx - 18, cy - 8), (cx - 38, cy - 8), (cx, cy - s), (cx + 38, cy - 8), (cx + 18, cy - 8), (cx + 18, cy + s)]
            else:
                pts = [(cx - 18, cy - s), (cx - 18, cy + 8), (cx - 38, cy + 8), (cx, cy + s), (cx + 38, cy + 8), (cx + 18, cy + 8), (cx + 18, cy - s)]
            draw.polygon(pts, fill=crgb, outline=COLORS["ink"])
        q = f"图中一共有多少个{t_dname}的{t_cname}箭头？只输出数字。"
        params = {"target_color": t_ckey, "target_dir": t_dkey, "count": count}

    elif archetype == "coord_plane":
        sub = rng.choice(["dist", "area"])
        if sub == "dist":
            a, b, c = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (4, 3, 5), (8, 6, 10)])
            sx = rng.choice([-1, 1])
            sy = rng.choice([-1, 1])
            x1 = rng.randint(-4, 4)
            y1 = rng.randint(-4, 4)
            x2 = x1 + sx * (a if a <= 8 else 6)
            y2 = y1 + sy * (b if b <= 8 else 8)
            if abs(x2) > 6 or abs(y2) > 6:
                x1, y1, x2, y2 = -2, -2, -2 + 3, -2 + 4
                c = 5
            else:
                c = int(round(math.hypot(x2 - x1, y2 - y1)))
            ans = float(c)
        else:
            x1, y1 = rng.randint(-4, 1), rng.randint(-3, 2)
            dx = rng.randint(3, 6)
            dy = rng.randint(3, 6)
            if (dx * dy) % 2 != 0:
                dx += 1
            x2, y2 = x1 + dx, y1 + dy
            ans = float(dx * dy // 2)
        ox, oy = W2 / 2, H2 / 2
        unit = 62
        for k in range(-6, 7):
            gx = ox + k * unit
            gy = oy - k * unit
            draw.line([(gx, oy - 6 * unit), (gx, oy + 6 * unit)], fill=COLORS["grid"], width=2)
            draw.line([(ox - 6 * unit, gy), (ox + 6 * unit, gy)], fill=COLORS["grid"], width=2)
        draw.line([(ox - 6.5 * unit, oy), (ox + 6.5 * unit, oy)], fill=COLORS["ink"], width=6)
        draw.line([(ox, oy + 6.5 * unit), (ox, oy - 6.5 * unit)], fill=COLORS["ink"], width=6)
        for k in (-4, -2, 2, 4):
            _text_center(draw, (ox + k * unit, oy + 28), str(k), f_sm, COLORS["muted"])
            _text_center(draw, (ox - 30, oy - k * unit), str(k), f_sm, COLORS["muted"])
        _text_center(draw, (ox + 6.7 * unit, oy + 24), "x", f_sm, COLORS["ink"])
        _text_center(draw, (ox - 24, oy - 6.6 * unit), "y", f_sm, COLORS["ink"])
        P = (ox + x1 * unit, oy - y1 * unit)
        Q = (ox + x2 * unit, oy - y2 * unit)
        if sub == "area":
            R = (Q[0], P[1])
            draw.polygon([P, Q, R], fill=COLORS["green_fill"], outline=COLORS["green"])
            draw.line([P, Q, R, P], fill=COLORS["green"], width=6)
            _text_center(draw, (R[0] + 55, R[1] + 24), f"R({x2},{y1})", f_sm, COLORS["green"], pad=3)
            q = f"如图平面直角坐标系中，点 P({x1},{y1})、Q({x2},{y2})、R({x2},{y1}) 构成直角三角形，求该三角形的面积。只输出数字。"
        else:
            draw.line([P, Q], fill=COLORS["blue"], width=8)
            q = f"如图平面直角坐标系中，求点 P({x1},{y1}) 与点 Q({x2},{y2}) 之间的直线距离。只输出数字。"
        draw.ellipse([P[0] - 11, P[1] - 11, P[0] + 11, P[1] + 11], fill=COLORS["red"])
        draw.ellipse([Q[0] - 11, Q[1] - 11, Q[0] + 11, Q[1] + 11], fill=COLORS["red"])
        _text_center(draw, (P[0] - 58, P[1] + 34), f"P({x1},{y1})", f_sm, COLORS["red"], pad=3)
        _text_center(draw, (Q[0] + 58, Q[1] - 34), f"Q({x2},{y2})", f_sm, COLORS["red"], pad=3)
        params = {"sub": sub, "P": [x1, y1], "Q": [x2, y2]}

    elif archetype == "open_box_volume":
        s = rng.randint(10, 24)
        c = rng.randint(2, max(2, (s - 4) // 2))
        ans = float((s - 2 * c) * (s - 2 * c) * c)
        side_px = 580
        x0, y0 = (W2 - side_px) // 2, (H2 - side_px) // 2 + 10
        cp = int(side_px * c / s)
        draw.rectangle([x0, y0, x0 + side_px, y0 + side_px], fill=COLORS["blue_fill"], outline=COLORS["ink"], width=7)
        # 4 corner cutouts
        for cx0, cy0 in [
            (x0, y0), (x0 + side_px - cp, y0),
            (x0, y0 + side_px - cp), (x0 + side_px - cp, y0 + side_px - cp),
        ]:
            draw.rectangle([cx0, cy0, cx0 + cp, cy0 + cp], fill=COLORS["bg"], outline=COLORS["red"], width=6)
            draw.line([(cx0, cy0), (cx0 + cp, cy0 + cp)], fill=COLORS["red"], width=4)
        _text_center(draw, (W2 / 2, y0 - 44), f"正方形纸板边长 = {s}", f_lg, COLORS["ink"])
        _text_center(draw, (x0 + side_px + 90, y0 + cp / 2), f"切角 c={c}", f_md, COLORS["red"])
        _text_center(draw, (W2 / 2, H2 / 2 + 10), f"折起高度 = {c}", f_md, COLORS["blue"])
        q = f"如图，一块边长为 {s} 的正方形纸板，在四个角各剪去边长为 {c} 的小正方形后折成无盖长方体盒子，求盒子的容积。只输出数字。"
        params = {"s": s, "c": c}

    elif archetype == "clock_angle":
        is_angle = True
        hour = rng.randint(1, 12)
        minute = rng.choice([0, 10, 12, 15, 20, 24, 30, 36, 40, 45, 48, 50])
        h_ang = (hour % 12) * 30.0 + minute * 0.5
        m_ang = minute * 6.0
        diff = abs(h_ang - m_ang) % 360.0
        ans = round(min(diff, 360.0 - diff), 2)
        cx, cy, rad = W2 / 2, H2 / 2, 340
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=COLORS["bg"], outline=COLORS["ink"], width=10)
        for k in range(1, 13):
            a = math.radians(k * 30 - 90)
            tx, ty = cx + (rad - 58) * math.cos(a), cy + (rad - 58) * math.sin(a)
            _text_center(draw, (tx, ty), str(k), f_md, COLORS["ink"])
            ox1, oy1 = cx + (rad - 20) * math.cos(a), cy + (rad - 20) * math.sin(a)
            ox2, oy2 = cx + rad * math.cos(a), cy + rad * math.sin(a)
            draw.line([(ox1, oy1), (ox2, oy2)], fill=COLORS["ink"], width=6)
        ha = math.radians(h_ang - 90)
        ma = math.radians(m_ang - 90)
        draw.line([(cx, cy), (cx + 185 * math.cos(ha), cy + 185 * math.sin(ha))], fill=COLORS["red"], width=12)
        draw.line([(cx, cy), (cx + 265 * math.cos(ma), cy + 265 * math.sin(ma))], fill=COLORS["blue"], width=8)
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=COLORS["ink"])
        q = f"如图时钟显示时间为 {hour}:{minute:02d}，求时针与分针之间较小的夹角（度）。只输出数字。"
        params = {"hour": hour, "minute": minute}

    else:  # shaded_inside_rect
        sub = rng.choice(["triangle", "trapezoid"])
        W = rng.randint(8, 20)
        H = rng.randint(6, 14)
        bx, by = 760, 480
        x0, y0 = (W2 - bx) // 2, (H2 - by) // 2
        draw.rectangle([x0, y0, x0 + bx, y0 + by], fill=COLORS["bg"], outline=COLORS["ink"], width=7)
        if sub == "triangle":
            top_frac = rng.choice([0.2, 0.3, 0.4, 0.5, 0.6, 0.75])
            px = x0 + bx * top_frac
            draw.polygon([(x0, y0 + by), (x0 + bx, y0 + by), (px, y0)], fill=COLORS["green_fill"], outline=COLORS["ink"])
            draw.line([(x0, y0 + by), (px, y0), (x0 + bx, y0 + by)], fill=COLORS["ink"], width=6)
            ans = float(W * H / 2)
            _text_center(draw, (W2 / 2, y0 + by + 48), f"{W}", f_lg, COLORS["ink"])
            _text_center(draw, (x0 - 52, y0 + by / 2), f"{H}", f_lg, COLORS["ink"])
            q = f"如图，一个长方形长为 {W}、宽为 {H}，内部绿色三角形底边为长方形底边、顶点在对边上，求绿色三角形的面积。只输出数字。"
            params = {"sub": sub, "W": W, "H": H}
        else:
            top_base = rng.randint(2, W - 2)
            if (top_base + W) * H % 2 != 0:
                if top_base + 1 < W:
                    top_base += 1
                else:
                    top_base -= 1
            tb_px = bx * top_base / W
            draw.polygon([(x0, y0 + by), (x0 + bx, y0 + by), (x0 + tb_px, y0), (x0, y0)], fill=COLORS["amber_fill"], outline=COLORS["ink"])
            draw.line([(x0, y0 + by), (x0 + bx, y0 + by), (x0 + tb_px, y0), (x0, y0), (x0, y0 + by)], fill=COLORS["ink"], width=6)
            ans = float((top_base + W) * H / 2)
            _text_center(draw, (W2 / 2, y0 + by + 48), f"{W}", f_lg, COLORS["ink"])
            _text_center(draw, (x0 + tb_px / 2, y0 - 42), f"{top_base}", f_lg, COLORS["red"])
            _text_center(draw, (x0 - 52, y0 + by / 2), f"{H}", f_lg, COLORS["ink"])
            q = f"如图，一个长方形长为 {W}、宽为 {H}，内部阴影梯形的上底为 {top_base}、下底为 {W}，求阴影梯形的面积。只输出数字。"
            params = {"sub": sub, "W": W, "H": H, "top_base": top_base}

    sha = _save_canvas(img, out_path)
    options, correct_letter = _make_options(ans, rng, is_angle=is_angle)
    return {
        "archetype": archetype,
        "params": params,
        "raw_prompt": q,
        "ans": _fmt_num(ans),
        "ans_float": float(ans),
        "options": options,
        "correct_letter": correct_letter,
        "image_sha256": sha,
    }


def generate_all(count: int, seed: int, img_dir: Path, specs_out: Path) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        arch = ARCHETYPES[i % len(ARCHETYPES)]
        fname = f"v4_math_{i:04d}.png"
        out_path = img_dir / fname
        spec = render_archetype(arch, rng, out_path)
        spec["id"] = f"v4_math_{i:04d}"
        spec["image_rel"] = f"images/v4/math/{fname}"
        spec["seed"] = seed
        specs.append(spec)
    specs_out.parent.mkdir(parents=True, exist_ok=True)
    specs_out.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[MATH-GEN] generated {len(specs)} diagrams -> {specs_out}", flush=True)
    return specs


# ---------------------------------------------------------------------------
# Isolated Python [CALC] sandbox (matches harness.sandbox.eval_math_calc)
# ---------------------------------------------------------------------------

_CALC_WORKER = r'''
import ast, builtins, contextlib, io, json, sys

ALLOWED = set(
    "math cmath collections itertools functools operator heapq re bisect string "
    "statistics fractions decimal typing random array copy datetime numbers".split()
)
modules = {n: __import__(n) for n in sorted(ALLOWED)}

def _load(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules or any(n.startswith("_") or n == "*" for n in fromlist or ()):
        raise ImportError("disallowed")
    return modules[name]

safe = {k: v for k, v in vars(builtins).items() if k not in {
    "open", "eval", "exec", "compile", "input", "breakpoint", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "help", "exit", "quit", "__loader__", "__spec__"
}}
safe["__import__"] = _load

code = json.loads(sys.stdin.read())["code"]
tree = ast.parse(code)
for node in ast.walk(tree):
    if isinstance(node, ast.Attribute) and node.attr.startswith("_") and node.attr != "__add__":
        raise PermissionError("private attr")
    if isinstance(node, ast.Import) and any(a.name not in ALLOWED for a in node.names):
        raise ImportError("bad import")
    if isinstance(node, ast.ImportFrom) and (node.level or node.module not in ALLOWED or any(a.name.startswith("_") or a.name == "*" for a in node.names)):
        raise ImportError("bad import")

cap = io.StringIO()
with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(cap):
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body.pop()
        env = {"__name__": "submission", "__builtins__": safe.copy()}
        exec(compile(tree, "submission.py", "exec"), env)
        val = eval(compile(ast.Expression(last.value), "submission.py", "eval"), env)
    else:
        env = {"__name__": "submission", "__builtins__": safe.copy()}
        exec(compile(tree, "submission.py", "exec"), env)
        val = env.get("result", env.get("answer"))
    if val is None:
        lines = cap.getvalue().strip().splitlines()
        val = lines[-1] if lines else None
print(json.dumps({"status": "done", "result": float(val)}))
'''


def strip_fences(text: str) -> str:
    s = _THINK_RE.sub("", text or "").strip()
    m = re.search(r"```(?:python|py)?\s*\r?\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
        return "\n".join(lines[1:]).strip()
    return s


def eval_calc_sandbox(code: str, timeout_s: float = 3.0) -> tuple[bool, float | None, str]:
    with tempfile.TemporaryDirectory(prefix="v4-calc-") as td:
        p = Path(td) / "w.py"
        p.write_text(_CALC_WORKER, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8", str(p)],
                input=json.dumps({"code": code}),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, None, "timeout"
        if proc.returncode != 0:
            return False, None, (proc.stderr or "err")[:120]
        try:
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            return True, float(out["result"]), ""
        except Exception as exc:
            return False, None, str(exc)[:120]


def build_calc_prompt(raw_prompt: str) -> str:
    return (
        f"[CALC]\n{raw_prompt}\n"
        "用 Python 标准库写可执行计算脚本，最后一行是数值表达式或 result 变量，只输出代码。"
    )


def build_choice_prompt(raw_prompt_with_opts: str) -> str:
    return f"[CHOICE]\n{raw_prompt_with_opts}\n仅输出一个 A-D 字母。\n答案："


def call_vision_calc(base_url: str, model: str, img_path: Path, prompt: str, timeout_s: float = 90.0) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content") or ""


def verify_specs(
    specs: list[dict[str, Any]],
    *,
    root_dir: Path,
    base_url: str,
    model: str,
    output_jsonl: Path,
    stats_out: Path,
    limit: int = 0,
    wall_time_s: float = 1200.0,
) -> dict[str, Any]:
    subset = specs[:limit] if limit > 0 else specs
    t0 = time.perf_counter()
    deadline = t0 + wall_time_s

    total_tried = 0
    total_exec_ok = 0
    total_match = 0
    arch_tried: Counter[str] = Counter()
    arch_match: Counter[str] = Counter()
    fail_reasons: Counter[str] = Counter()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fh = output_jsonl.open("w", encoding="utf-8")
    try:
        for i, spec in enumerate(subset):
            if time.perf_counter() >= deadline:
                print(f"[MATH-VER] wall-time cap reached at {i}/{len(subset)}", flush=True)
                break
            arch = spec["archetype"]
            img_path = root_dir / spec["image_rel"]
            calc_prompt = build_calc_prompt(spec["raw_prompt"])
            total_tried += 1
            arch_tried[arch] += 1
            try:
                raw_resp = call_vision_calc(base_url, model, img_path, calc_prompt)
            except Exception as exc:
                fail_reasons[f"api:{type(exc).__name__}"] += 1
                continue

            code = strip_fences(raw_resp)
            if not code:
                fail_reasons["empty_code"] += 1
                continue

            ok, val, err = eval_calc_sandbox(code)
            if not ok or val is None:
                fail_reasons["sandbox_fail"] += 1
                continue
            total_exec_ok += 1

            if abs(val - float(spec["ans_float"])) <= 1e-4:
                total_match += 1
                arch_match[arch] += 1
                meta_base = {
                    "source": "v4_visual_math",
                    "archetype": arch,
                    "image_sha256": spec["image_sha256"],
                    "seed": spec["seed"],
                    "verified_calc": True,
                }
                sid = spec["id"]
                img_rel = spec["image_rel"]
                # 1) [MATH]
                fh.write(json.dumps({
                    "id": f"{sid}_math",
                    "kind": "math",
                    "prefix": "[MATH]",
                    "image": img_rel,
                    "prompt": f"[MATH]\n{spec['raw_prompt']}",
                    "target": spec["ans"],
                    "meta": {**meta_base, "subtask": "direct"},
                }, ensure_ascii=False) + "\n")
                # 2) [CALC]
                fh.write(json.dumps({
                    "id": f"{sid}_calc",
                    "kind": "math",
                    "prefix": "[CALC]",
                    "image": img_rel,
                    "prompt": calc_prompt,
                    "target": code,
                    "meta": {**meta_base, "subtask": "calc"},
                }, ensure_ascii=False) + "\n")
                # 3) [CHOICE]
                q_opts = _build_raw_prompt_with_options(spec["raw_prompt"], spec["options"])
                fh.write(json.dumps({
                    "id": f"{sid}_choice",
                    "kind": "math",
                    "prefix": "[CHOICE]",
                    "image": img_rel,
                    "prompt": build_choice_prompt(q_opts),
                    "target": spec["correct_letter"],
                    "meta": {**meta_base, "subtask": "choice", "options": spec["options"]},
                }, ensure_ascii=False) + "\n")
                fh.flush()
            else:
                fail_reasons["value_mismatch"] += 1

            if (i + 1) % 20 == 0 or (i + 1) == len(subset):
                el = time.perf_counter() - t0
                print(
                    f"[MATH-VER] {i+1}/{len(subset)} match={total_match} "
                    f"({total_match/max(1,total_tried):.1%}) exec_ok={total_exec_ok} elapsed={el:.0f}s",
                    flush=True,
                )
    finally:
        fh.close()

    elapsed_s = time.perf_counter() - t0
    arch_rates = {
        a: {
            "tried": arch_tried[a],
            "matched": arch_match[a],
            "rate": round(arch_match[a] / max(1, arch_tried[a]), 4),
        }
        for a in ARCHETYPES
        if arch_tried[a] > 0
    }
    stats = {
        "factory": "synth_v4_visual_math",
        "tried": total_tried,
        "exec_ok": total_exec_ok,
        "matched_diagrams": total_match,
        "emitted_rows": total_match * 3,
        "calc_match_rate": round(total_match / max(1, total_tried), 4),
        "exec_ok_rate": round(total_exec_ok / max(1, total_tried), 4),
        "elapsed_s": round(elapsed_s, 2),
        "archetype_rates": arch_rates,
        "fail_reasons": dict(fail_reasons),
        "output": str(output_jsonl),
    }
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "verify"], required=True)
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--root-dir", type=Path, default=Path("/tmp/lmfs_v4_factory"))
    ap.add_argument("--specs", type=Path, default=Path("/tmp/lmfs_v4_factory/v4_math_specs.json"))
    ap.add_argument("--output", type=Path, default=Path("/tmp/lmfs_v4_factory/v4_math_diagrams.jsonl"))
    ap.add_argument("--stats-out", type=Path, default=Path("/tmp/lmfs_v4_factory/v4_math_stats.json"))
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wall-time-s", type=float, default=1200.0)
    args = ap.parse_args()

    if args.mode == "generate":
        generate_all(args.count, args.seed, args.root_dir / "images/v4/math", args.specs)
        return 0
    specs = json.loads(args.specs.read_text(encoding="utf-8"))
    verify_specs(
        specs,
        root_dir=args.root_dir,
        base_url=args.base_url,
        model=args.model,
        output_jsonl=args.output,
        stats_out=args.stats_out,
        limit=args.limit,
        wall_time_s=args.wall_time_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
