"""V4 Procedural Visual Rebus / Symbol / City / Xiehouyu Picture Factory.

Generates 350+ crisp 2x supersampled PNG puzzles using pure Pillow + wqy-zenhei.ttc,
strictly excluding ALL bank52_exclusion_hashes.json (picture_answers + picture_prompts).
Runs a sequential Visual Solvability Gate (STRICTLY MAX_WORKERS=1, temperature=0.0)
feeding ONLY (image, prompt) to qwen4-35b-a3b on RTX3090x2.
Emits exact [PICTURE] JSONL rows + 30% extra `首字提示：<first_char>` rows.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import random
import re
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

W2, H2 = 1280, 960
W1, H1 = 640, 480

COLORS = {
    "bg": (252, 251, 247),
    "card": (255, 255, 255),
    "border": (203, 213, 225),
    "ink": (20, 24, 31),
    "muted": (100, 116, 139),
    "blue": (29, 78, 216),
    "blue_soft": (219, 234, 254),
    "red": (185, 28, 28),
    "red_soft": (254, 226, 226),
    "green": (21, 128, 61),
    "green_soft": (220, 252, 231),
    "amber": (180, 83, 9),
    "amber_soft": (254, 243, 199),
    "purple": (109, 40, 217),
    "purple_soft": (237, 233, 254),
    "gold": (217, 119, 6),
    "black": (15, 23, 42),
    "gray": (148, 163, 184),
}


def norm_text(s: str) -> str:
    return _PUNCT_RE.sub("", str(s or "")).strip().lower()


def norm_sha256(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()


def _font(size: int) -> Any:
    return ImageFont.truetype(FONT_PATH, size)


def _new_card(accent: tuple[int, int, int] = COLORS["blue"]) -> tuple[Any, Any]:
    img = Image.new("RGB", (W2, H2), COLORS["bg"])
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([48, 48, W2 - 48, H2 - 48], radius=36, fill=COLORS["card"], outline=COLORS["border"], width=6)
    draw.rounded_rectangle([48, 48, W2 - 48, 72], radius=12, fill=accent)
    return img, draw


def _save_card(img: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    small = img.resize((W1, H1), Image.Resampling.LANCZOS)
    small.save(out_path, format="PNG", optimize=True)
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def _text_center(draw: Any, xy: tuple[float, float], text: str, font: Any, fill: tuple[int, int, int] = COLORS["ink"]) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = xy[0] - tw / 2 - bbox[0]
    y = xy[1] - th / 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)


def _draw_rotated_text(base_img: Any, center: tuple[int, int], text: str, font: Any, fill: tuple[int, int, int], angle: float) -> None:
    tmp = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    bbox = td.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    td.text((300 - tw / 2 - bbox[0], 300 - th / 2 - bbox[1]), text, font=font, fill=fill + (255,))
    rot = tmp.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    bx = int(center[0] - rot.width / 2)
    by = int(center[1] - rot.height / 2)
    base_img.paste(rot, (bx, by), rot)


def _draw_arrow(draw: Any, start: tuple[float, float], end: tuple[float, float], color: tuple[int, int, int], width: int = 12, head: int = 34) -> None:
    draw.line([start, end], fill=color, width=width)
    ang = math.atan2(end[1] - start[1], end[0] - start[0])
    p1 = (end[0] - head * math.cos(ang - 0.5), end[1] - head * math.sin(ang - 0.5))
    p2 = (end[0] - head * math.cos(ang + 0.5), end[1] - head * math.sin(ang + 0.5))
    draw.polygon([end, p1, p2], fill=color)


def _draw_compass(draw: Any, cx: int, cy: int, r: int, highlight: str) -> None:
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS["blue_soft"], outline=COLORS["blue"], width=6)
    f = _font(32)
    dirs = [("北", 0, -r - 36), ("南", 0, r + 36), ("西", -r - 36, 0), ("东", r + 36, 0)]
    for lbl, dx, dy in dirs:
        col = COLORS["red"] if lbl in highlight else COLORS["muted"]
        _text_center(draw, (cx + dx, cy + dy), lbl, f, col)
    # draw arrow toward highlight
    vec_map = {"北": (0, -1), "南": (0, 1), "西": (-1, 0), "东": (1, 0)}
    vx, vy = 0, 0
    for ch, (dx, dy) in vec_map.items():
        if ch in highlight:
            vx += dx
            vy += dy
    if vx != 0 or vy != 0:
        norm = math.hypot(vx, vy)
        vx, vy = vx / norm, vy / norm
        _draw_arrow(draw, (cx - vx * r * 0.35, cy - vy * r * 0.35), (cx + vx * r * 0.78, cy + vy * r * 0.78), COLORS["red"], width=12, head=30)


# ---------------------------------------------------------------------------
# Curated seed templates (will be strictly filtered against bank52 hashes!)
# ---------------------------------------------------------------------------

NUMBER_IDIOM_SEEDS: list[dict[str, Any]] = [
    {"ans": "不三不四", "display": "7 ÷ 2 = ?", "sub": "除不尽的小数是……", "color": "blue"},
    {"ans": "无独有偶", "display": "2   4   6   8", "sub": "没有单数，全是……", "color": "purple"},
    {"ans": "一分为二", "display": "1 ÷ 2 = 1/2", "sub": "数字被分成两半", "color": "green"},
    {"ans": "得寸进尺", "display": "9 寸 + 1 寸 = 1 尺", "sub": "长度单位进位", "color": "amber"},
    {"ans": "千方百计", "display": "1000² = 100 × 100 × 100", "sub": "数学等式", "color": "red"},
    {"ans": "一刻千金", "display": "15 分钟 = 1000 两黄金", "sub": "时间与价值", "color": "amber"},
    {"ans": "陆续不断", "display": "20 ÷ 3 = 6.6666…", "sub": "循环小数", "color": "blue"},
    {"ans": "一举两得", "display": "1 → 2", "sub": "做一次，获得两份", "color": "green"},
    {"ans": "七上八下", "display": "7 ↑    8 ↓", "sub": "数字的方向", "color": "red"},
    {"ans": "三五成群", "display": "3 5   3 5   3 5", "sub": "结伴聚集", "color": "blue"},
    {"ans": "十全十美", "display": "10 / 10  ★★★", "sub": "满分评价", "color": "amber"},
    {"ans": "百发百中", "display": "100 / 100  ◎", "sub": "射箭命中率", "color": "red"},
    {"ans": "半斤八两", "display": "0.5 斤 = 8 两", "sub": "旧制重量换算", "color": "purple"},
    {"ans": "一穷二白", "display": "1 穷   2 白", "sub": "数字与形容词", "color": "ink"},
    {"ans": "三心二意", "display": "♥ ♥ ♥   +   意 意", "sub": "数量组合", "color": "red"},
    {"ans": "五花八门", "display": "✿×5   +   门×8", "sub": "种类繁多", "color": "green"},
    {"ans": "九牛一毛", "display": "牛×9   :   毛×1", "sub": "比例对比", "color": "blue"},
    {"ans": "千钧一发", "display": "30000 斤  ÷  1 根头发", "sub": "极度危险", "color": "red"},
    {"ans": "万无一失", "display": "10000 - 0 = 10000", "sub": "没有一次失败", "color": "green"},
    {"ans": "百里挑一", "display": "100 → 1", "sub": "精选比例", "color": "purple"},
    {"ans": "千里挑一", "display": "1000 → 1", "sub": "极难选出", "color": "blue"},
    {"ans": "一箭双雕", "display": "1 箭 → 雕 雕", "sub": "一次射中两个目标", "color": "amber"},
    {"ans": "事半功倍", "display": "努力 × 0.5  →  成果 × 2", "sub": "效率公式", "color": "green"},
    {"ans": "事倍功半", "display": "努力 × 2  →  成果 × 0.5", "sub": "效率公式", "color": "red"},
    {"ans": "一诺千金", "display": "1 句承诺 = 1000 两金", "sub": "诚信等式", "color": "amber"},
    {"ans": "独一无二", "display": "1 ≠ 2   (仅此一个)", "sub": "数字唯一", "color": "blue"},
    {"ans": "接二连三", "display": "→ 2 → 3 →", "sub": "连续不断", "color": "green"},
    {"ans": "五光十色", "display": "5 光  +  10 色", "sub": "色彩绚丽", "color": "purple"},
    {"ans": "四分五裂", "display": "1 ÷ 4   /   1 ÷ 5", "sub": "裂成多块", "color": "red"},
    {"ans": "一曝十寒", "display": "1 ☀   :   10 ❄", "sub": "冷暖天数比", "color": "blue"},
    {"ans": "一字千金", "display": "1 字 = 1000 金", "sub": "文章极佳", "color": "amber"},
    {"ans": "一言九鼎", "display": "1 言 = 9 鼎", "sub": "分量极重", "color": "purple"},
    {"ans": "九死一生", "display": "9 死   :   1 生", "sub": "极其危险", "color": "red"},
    {"ans": "三令五申", "display": "3 令   +   5 申", "sub": "反复告诫", "color": "blue"},
    {"ans": "一呼百应", "display": "1 呼  →  100 应", "sub": "响应众多", "color": "green"},
    {"ans": "四通八达", "display": "4 方向  +  8 通路", "sub": "交通便利", "color": "blue"},
    {"ans": "一石二鸟", "display": "1 石  →  2 鸟", "sub": "一举两得", "color": "green"},
    {"ans": "半途而废", "display": "50%  ✕  停止", "sub": "未完成即放弃", "color": "red"},
    {"ans": "双管齐下", "display": "2 笔管  ↓ ↓", "sub": "同时进行", "color": "purple"},
    {"ans": "两全其美", "display": "A ✓   B ✓", "sub": "双方都圆满", "color": "green"},
    {"ans": "千变万化", "display": "1000 变  +  10000 化", "sub": "变化极多", "color": "purple"},
    {"ans": "成千上万", "display": "≥ 1000   →   10000+", "sub": "数量极多", "color": "amber"},
    {"ans": "屈指可数", "display": "1  2  3  (手指够数)", "sub": "数量很少", "color": "blue"},
    {"ans": "一刀两断", "display": "1 刀  |  左  右", "sub": "彻底决裂", "color": "red"},
    {"ans": "百思不解", "display": "思考 × 100  =  ?", "sub": "始终想不通", "color": "purple"},
    {"ans": "一举成名", "display": "1 举  →  ★ 名扬天下", "sub": "一次成功", "color": "amber"},
    {"ans": "十拿九稳", "display": "9 / 10  ≈  90%", "sub": "非常有把握", "color": "green"},
    {"ans": "万象更新", "display": "10000 象  →  NEW", "sub": "新春气象", "color": "red"},
    {"ans": "三番五次", "display": "3 番   5 次", "sub": "重复很多次", "color": "blue"},
    {"ans": "一毛不拔", "display": "0.1 元  ✕  绝不给", "sub": "极度吝啬", "color": "amber"},
    {"ans": "二话不说", "display": "第 2 句  ✕  沉默", "sub": "毫不犹豫", "color": "ink"},
    {"ans": "五湖四海", "display": "5 湖  +  4 海", "sub": "全国各地", "color": "blue"},
    {"ans": "千军万马", "display": "1000 军  +  10000 马", "sub": "声势浩大", "color": "red"},
    {"ans": "一心一意", "display": "1 心  +  1 意", "sub": "非常专心", "color": "green"},
    {"ans": "一目十行", "display": "1 眼  →  10 行文字", "sub": "阅读极快", "color": "purple"},
    {"ans": "一叶知秋", "display": "1 片落叶  →  秋", "sub": "见微知著", "color": "amber"},
    {"ans": "一帆风顺", "display": "1 帆  →→→  顺风", "sub": "旅途顺利", "color": "blue"},
    {"ans": "一丝不苟", "display": "0.001 误差  ✕", "sub": "极其认真", "color": "green"},
    {"ans": "一蹴而就", "display": "1 步  →  终点 ✓", "sub": "一次就成功", "color": "amber"},
    {"ans": "一鸣惊人", "display": "1 声啼鸣  →  ！", "sub": "突然表现非凡", "color": "red"},
]

LAYOUT_IDIOM_SEEDS: list[dict[str, Any]] = [
    {"ans": "颠倒黑白", "mode": "invert_bw", "text_top": "黑", "text_bot": "白"},
    {"ans": "顶天立地", "mode": "stack_tall", "text_top": "天", "text_bot": "地"},
    {"ans": "水落石出", "mode": "fall_out", "text_top": "水 ↓", "text_bot": "石 →"},
    {"ans": "心直口快", "mode": "straight_fast", "text_top": "心 |", "text_bot": "口 >>>"},
    {"ans": "大材小用", "mode": "big_small", "text_top": "材", "text_bot": "用"},
    {"ans": "轻重倒置", "mode": "tilt", "text_top": "轻", "text_bot": "重"},
    {"ans": "内外兼修", "mode": "nested_box", "text_top": "内", "text_bot": "外"},
    {"ans": "表里如一", "mode": "same_pair", "text_top": "表", "text_bot": "里"},
    {"ans": "黑白分明", "mode": "split_bw", "text_top": "黑", "text_bot": "白"},
    {"ans": "南辕北辙", "mode": "opp_arrows", "text_top": "南 ↑", "text_bot": "北 ↓"},
    {"ans": "东奔西跑", "mode": "lr_arrows", "text_top": "东 ←", "text_bot": "西 →"},
    {"ans": "前后矛盾", "mode": "front_back", "text_top": "矛", "text_bot": "盾"},
    {"ans": "左顾右盼", "mode": "lr_look", "text_top": "顾 ←", "text_bot": "→ 盼"},
    {"ans": "上行下效", "mode": "up_down", "text_top": "上 →", "text_bot": "下 →"},
    {"ans": "画蛇添足", "mode": "label_card", "text_top": "蛇 + 足", "text_bot": "多此一举"},
    {"ans": "对牛弹琴", "mode": "label_card", "text_top": "琴 → 牛", "text_bot": "听不懂"},
    {"ans": "守株待兔", "mode": "label_card", "text_top": "木桩 + 等兔", "text_bot": "死守不变"},
    {"ans": "掩耳盗铃", "mode": "label_card", "text_top": "捂耳 + 偷铃", "text_bot": "自欺欺人"},
    {"ans": "井底之蛙", "mode": "label_card", "text_top": "井底 · 蛙", "text_bot": "见识短浅"},
    {"ans": "刻舟求剑", "mode": "label_card", "text_top": "船刻记号 + 剑落水", "text_bot": "不知变通"},
    {"ans": "亡羊补牢", "mode": "label_card", "text_top": "羊跑了 → 修圈", "text_bot": "补救不晚"},
    {"ans": "愚公移山", "mode": "label_card", "text_top": "锄头 × 坚持 → 山", "text_bot": "持之以恒"},
    {"ans": "狐假虎威", "mode": "label_card", "text_top": "狐 → 虎后面走", "text_bot": "借势吓人"},
    {"ans": "拔苗助长", "mode": "label_card", "text_top": "苗 ↑↑ (硬拉)", "text_bot": "急于求成"},
    {"ans": "买椟还珠", "mode": "label_card", "text_top": "要盒子 · 还珍珠", "text_bot": "舍本逐末"},
    {"ans": "鹤立鸡群", "mode": "big_small", "text_top": "鹤", "text_bot": "鸡群"},
    {"ans": "本末倒置", "mode": "upside_down", "text_top": "本", "text_bot": "末"},
    {"ans": "天翻地覆", "mode": "upside_down", "text_top": "天", "text_bot": "地"},
    {"ans": "字里行间", "mode": "grid_char", "text_top": "字", "text_bot": "行"},
    {"ans": "大同小异", "mode": "big_small", "text_top": "同", "text_bot": "异"},
    {"ans": "深入浅出", "mode": "depth_pair", "text_top": "深 ↓", "text_bot": "浅 ↑"},
    {"ans": "喜出望外", "mode": "nested_box", "text_top": "喜", "text_bot": "望"},
    {"ans": "青黄不接", "mode": "split_color", "text_top": "青", "text_bot": "黄"},
    {"ans": "红男绿女", "mode": "split_color_rg", "text_top": "男", "text_bot": "女"},
    {"ans": "大惊小怪", "mode": "big_small", "text_top": "惊", "text_bot": "怪"},
    {"ans": "异口同声", "mode": "label_card", "text_top": "口 口 口 → 同声", "text_bot": "意见一致"},
    {"ans": "目中无人", "mode": "nested_box", "text_top": "目 (空)", "text_bot": "无 人"},
    {"ans": "水火不容", "mode": "opp_arrows", "text_top": "水 ✕", "text_bot": "✕ 火"},
    {"ans": "举棋不定", "mode": "label_card", "text_top": "♟  ?  ♟", "text_bot": "犹豫不决"},
    {"ans": "雪中送炭", "mode": "label_card", "text_top": "❄ 雪  +  ● 炭", "text_bot": "危难相助"},
    {"ans": "锦上添花", "mode": "label_card", "text_top": "丝绸  +  ✿ 花", "text_bot": "好上加好"},
    {"ans": "如鱼得水", "mode": "label_card", "text_top": "鱼  +  〰 水", "text_bot": "非常契合"},
    {"ans": "望梅止渴", "mode": "label_card", "text_top": "眼看 梅子 → 不渴", "text_bot": "空想安慰"},
    {"ans": "画饼充饥", "mode": "label_card", "text_top": "纸上画 ◯ 饼", "text_bot": "不能解饿"},
    {"ans": "门庭若市", "mode": "label_card", "text_top": "门前 = 集市 人挤人", "text_bot": "来客极多"},
    {"ans": "风和日丽", "mode": "label_card", "text_top": "☀ 明媚 + 微风拂面", "text_bot": "天气晴好"},
    {"ans": "胸有成竹", "mode": "label_card", "text_top": "胸口  ←  完整竹子", "text_bot": "事前有谱"},
    {"ans": "水滴石穿", "mode": "label_card", "text_top": "💧 × ∞  →  石头穿孔", "text_bot": "坚持成功"},
    {"ans": "铁杵磨针", "mode": "label_card", "text_top": "粗铁棒  →  细绣花针", "text_bot": "苦工成事"},
    {"ans": "一盘散沙", "mode": "label_card", "text_top": "盘里：· · · · · 沙", "text_bot": "缺乏团结"},
]

CITY_SEEDS: list[dict[str, Any]] = [
    {"ans": "北京", "dir": "北", "clue": "首都 · 故宫 · 长城"},
    {"ans": "上海", "dir": "东", "clue": "东方明珠 · 黄浦江"},
    {"ans": "天津", "dir": "北", "clue": "海河 · 狗不理 · 津门"},
    {"ans": "重庆", "dir": "西", "clue": "山城 · 雾都 · 火锅"},
    {"ans": "南京", "dir": "南", "clue": "六朝古都 · 中山陵"},
    {"ans": "西安", "dir": "西", "clue": "兵马俑 · 古城墙 · 大雁塔"},
    {"ans": "杭州", "dir": "东", "clue": "西湖 · 断桥 · 龙井茶"},
    {"ans": "苏州", "dir": "东", "clue": "古典园林 · 寒山寺"},
    {"ans": "成都", "dir": "西", "clue": "大熊猫 · 宽窄巷子"},
    {"ans": "广州", "dir": "南", "clue": "花城 · 羊城 · 早茶"},
    {"ans": "深圳", "dir": "南", "clue": "鹏城 · 改革开放窗口"},
    {"ans": "武汉", "dir": "中", "clue": "黄鹤楼 · 长江大桥"},
    {"ans": "长沙", "dir": "南", "clue": "岳麓山 · 橘子洲"},
    {"ans": "青岛", "dir": "东", "clue": "红瓦绿树 · 碧海蓝天"},
    {"ans": "厦门", "dir": "南", "clue": "鼓浪屿 · 鹭岛"},
    {"ans": "大连", "dir": "北", "clue": "星海广场 · 浪漫之都"},
    {"ans": "哈尔滨", "dir": "北", "clue": "冰城 · 冰雪大世界"},
    {"ans": "沈阳", "dir": "北", "clue": "盛京 · 沈阳故宫"},
    {"ans": "长春", "dir": "北", "clue": "汽车城 · 电影摇篮"},
    {"ans": "济南", "dir": "东", "clue": "泉城 · 趵突泉"},
    {"ans": "郑州", "dir": "中", "clue": "绿城 · 商都"},
    {"ans": "洛阳", "dir": "中", "clue": "牡丹花城 · 龙门石窟"},
    {"ans": "开封", "dir": "中", "clue": "清明上河园 · 古汴梁"},
    {"ans": "合肥", "dir": "东", "clue": "庐州 · 包公园"},
    {"ans": "福州", "dir": "南", "clue": "榕城 · 三坊七巷"},
    {"ans": "南昌", "dir": "南", "clue": "滕王阁 · 英雄城"},
    {"ans": "昆明", "dir": "西南", "clue": "春城 · 滇池"},
    {"ans": "贵阳", "dir": "西南", "clue": "林城 · 甲秀楼"},
    {"ans": "南宁", "dir": "南", "clue": "绿城 · 邕城"},
    {"ans": "桂林", "dir": "南", "clue": "漓江 · 山水甲天下"},
    {"ans": "海口", "dir": "南", "clue": "椰城 · 骑楼老街"},
    {"ans": "三亚", "dir": "南", "clue": "天涯海角 · 热带海滨"},
    {"ans": "拉萨", "dir": "西", "clue": "日光城 · 布达拉宫"},
    {"ans": "兰州", "dir": "西北", "clue": "牛肉面 · 黄河铁桥"},
    {"ans": "西宁", "dir": "西北", "clue": "夏都 · 青海湖门户"},
    {"ans": "银川", "dir": "西北", "clue": "塞上江南 · 贺兰山"},
    {"ans": "乌鲁木齐", "dir": "西北", "clue": "天山脚下 · 亚心之都"},
    {"ans": "呼和浩特", "dir": "北", "clue": "青城 · 草原明珠"},
    {"ans": "太原", "dir": "北", "clue": "龙城 · 晋祠"},
    {"ans": "石家庄", "dir": "北", "clue": "正定古城 · 赵州桥"},
    {"ans": "宁波", "dir": "东", "clue": "天一阁 · 东海港口"},
    {"ans": "温州", "dir": "东", "clue": "雁荡山 · 瓯江"},
    {"ans": "无锡", "dir": "东", "clue": "太湖明珠 · 鼋头渚"},
    {"ans": "扬州", "dir": "东", "clue": "瘦西湖 · 烟花三月"},
    {"ans": "徐州", "dir": "东", "clue": "云龙湖 · 彭城"},
    {"ans": "珠海", "dir": "南", "clue": "情侣路 · 日月贝"},
    {"ans": "佛山", "dir": "南", "clue": "武术之乡 · 祖庙"},
    {"ans": "东莞", "dir": "南", "clue": "虎门 · 制造名城"},
    {"ans": "泉州", "dir": "南", "clue": "海丝起点 · 东西塔"},
    {"ans": "汕头", "dir": "南", "clue": "鮀城 · 潮汕美食"},
]

XIEHOUYU_SEEDS: list[dict[str, Any]] = [
    {"front": "小葱拌豆腐", "ans": "一清二白"},
    {"front": "泥菩萨过江", "ans": "自身难保"},
    {"front": "肉包子打狗", "ans": "有去无回"},
    {"front": "黄鼠狼给鸡拜年", "ans": "没安好心"},
    {"front": "竹篮打水", "ans": "一场空"},
    {"front": "哑巴吃黄连", "ans": "有苦说不出"},
    {"front": "狗拿耗子", "ans": "多管闲事"},
    {"front": "猫哭耗子", "ans": "假慈悲"},
    {"front": "芝麻开花", "ans": "节节高"},
    {"front": "外甥打灯笼", "ans": "照旧"},
    {"front": "姜太公钓鱼", "ans": "愿者上钩"},
    {"front": "周瑜打黄盖", "ans": "一个愿打一个愿挨"},
    {"front": "刘备借荆州", "ans": "有借无还"},
    {"front": "诸葛亮借东风", "ans": "巧用天时"},
    {"front": "飞蛾扑火", "ans": "自取灭亡"},
    {"front": "电线杆上绑鸡毛", "ans": "好大的掸子"},
    {"front": "猪八戒照镜子", "ans": "里外不是人"},
    {"front": "八仙过海", "ans": "各显神通"},
    {"front": "千里送鹅毛", "ans": "礼轻情意重"},
    {"front": "盲人摸象", "ans": "以偏概全"},
    {"front": "纸老虎", "ans": "外强中干"},
    {"front": "打破砂锅", "ans": "问到底"},
    {"front": "画蛇添足", "ans": "多此一举"},
    {"front": "老鼠过街", "ans": "人人喊打"},
    {"front": "王婆卖瓜", "ans": "自卖自夸"},
    {"front": "门缝里看人", "ans": "把人看扁了"},
    {"front": "十五个吊桶打水", "ans": "七上八下"},
    {"front": "孔夫子搬家", "ans": "净是书"},
    {"front": "热锅上的蚂蚁", "ans": "团团转"},
    {"front": "擀面杖吹火", "ans": "一窍不通"},
    {"front": "水仙不开花", "ans": "装蒜"},
    {"front": "飞机上挂暖瓶", "ans": "高水平"},
    {"front": "老虎的屁股", "ans": "摸不得"},
    {"front": "兔子的尾巴", "ans": "长不了"},
    {"front": "秋后的蚂蚱", "ans": "蹦跶不了几天"},
    {"front": "井底之蛙", "ans": "目光短浅"},
    {"front": "哑巴吵架", "ans": "比手画脚"},
    {"front": "铁公鸡", "ans": "一毛不拔"},
    {"front": "骑驴看唱本", "ans": "走着瞧"},
    {"front": "大水冲了龙王庙", "ans": "自家人不认自家人"},
]


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def render_number_idiom(spec: dict[str, Any], out_path: Path) -> str:
    accent = COLORS.get(spec.get("color", "blue"), COLORS["blue"])
    img, draw = _new_card(accent)
    draw.rounded_rectangle([140, 220, W2 - 140, 680], radius=32, fill=(248, 250, 252), outline=accent, width=5)
    f_big = _font(86 if len(spec["display"]) <= 12 else 64)
    f_sub = _font(40)
    f_tag = _font(30)
    _text_center(draw, (W2 / 2, 145), "数字符号猜成语", f_tag, COLORS["muted"])
    _text_center(draw, (W2 / 2, 430), spec["display"], f_big, accent)
    _text_center(draw, (W2 / 2, 585), spec.get("sub", ""), f_sub, COLORS["muted"])
    _text_center(draw, (W2 / 2, 790), "请猜一个四字中文成语", _font(34), COLORS["ink"])
    return _save_card(img, out_path)


def render_layout_idiom(spec: dict[str, Any], out_path: Path) -> str:
    mode = spec.get("mode", "label_card")
    t1, t2 = spec["text_top"], spec["text_bot"]
    img, draw = _new_card(COLORS["purple"])
    _text_center(draw, (W2 / 2, 138), "看图猜成语", _font(32), COLORS["muted"])

    if mode == "invert_bw":
        draw.rectangle([180, 240, 640, 720], fill=COLORS["black"])
        draw.rectangle([640, 240, 1100, 720], fill=(241, 245, 249), outline=COLORS["ink"], width=5)
        _draw_rotated_text(img, (410, 480), t2, _font(180), COLORS["card"], 180)
        _draw_rotated_text(img, (870, 480), t1, _font(180), COLORS["black"], 180)
    elif mode == "split_bw":
        draw.rectangle([180, 240, 640, 720], fill=COLORS["black"])
        draw.rectangle([640, 240, 1100, 720], fill=COLORS["card"], outline=COLORS["ink"], width=6)
        _text_center(draw, (410, 480), t1, _font(170), COLORS["card"])
        _text_center(draw, (870, 480), t2, _font(170), COLORS["black"])
    elif mode == "big_small":
        _text_center(draw, (460, 480), t1, _font(240), COLORS["blue"])
        _text_center(draw, (870, 520), t2, _font(72), COLORS["red"])
    elif mode == "stack_tall":
        _text_center(draw, (640, 320), t1, _font(160), COLORS["blue"])
        draw.line([(460, 480), (820, 480)], fill=COLORS["gray"], width=6)
        _text_center(draw, (640, 640), t2, _font(160), COLORS["amber"])
    elif mode == "nested_box":
        draw.rounded_rectangle([320, 230, 960, 730], radius=28, fill=COLORS["blue_soft"], outline=COLORS["blue"], width=8)
        _text_center(draw, (640, 480), t1, _font(150), COLORS["blue"])
        _text_center(draw, (960 - 110, 230 + 60), t2, _font(44), COLORS["red"])
    elif mode == "upside_down":
        _draw_rotated_text(img, (440, 480), t1, _font(180), COLORS["blue"], 180)
        _draw_rotated_text(img, (840, 480), t2, _font(180), COLORS["red"], 180)
    elif mode == "split_color":
        _text_center(draw, (440, 480), t1, _font(190), COLORS["green"])
        draw.line([(610, 480), (670, 480)], fill=COLORS["red"], width=10)
        draw.line([(640, 450), (640, 510)], fill=COLORS["red"], width=10)
        _text_center(draw, (840, 480), t2, _font(190), COLORS["amber"])
    elif mode == "split_color_rg":
        _text_center(draw, (440, 480), t1, _font(190), COLORS["red"])
        _text_center(draw, (840, 480), t2, _font(190), COLORS["green"])
    elif mode in ("opp_arrows", "lr_arrows"):
        _text_center(draw, (420, 400), t1, _font(120), COLORS["blue"])
        _text_center(draw, (860, 560), t2, _font(120), COLORS["red"])
    else:
        draw.rounded_rectangle([150, 220, W2 - 150, 680], radius=32, fill=COLORS["purple_soft"], outline=COLORS["purple"], width=5)
        _text_center(draw, (W2 / 2, 415), t1, _font(86 if len(t1) <= 8 else 64), COLORS["purple"])
        _text_center(draw, (W2 / 2, 575), t2, _font(44), COLORS["muted"])

    _text_center(draw, (W2 / 2, 800), "请猜一个四字中文成语", _font(34), COLORS["ink"])
    return _save_card(img, out_path)


def render_city_puzzle(spec: dict[str, Any], out_path: Path) -> str:
    img, draw = _new_card(COLORS["blue"])
    _text_center(draw, (W2 / 2, 138), "看图猜中国城市名", _font(34), COLORS["muted"])
    d = spec.get("dir", "中")
    if d != "中":
        _draw_compass(draw, 330, 470, 120, d)
        clue_cx = 790
    else:
        draw.ellipse([210, 350, 450, 590], fill=COLORS["amber_soft"], outline=COLORS["amber"], width=6)
        _text_center(draw, (330, 470), "中", _font(96), COLORS["amber"])
        clue_cx = 790
    draw.rounded_rectangle([540, 260, 1140, 680], radius=28, fill=COLORS["blue_soft"], outline=COLORS["blue"], width=5)
    _text_center(draw, (clue_cx, 405), f"方位：{d}", _font(44), COLORS["blue"])
    _text_center(draw, (clue_cx, 520), spec["clue"], _font(42), COLORS["ink"])
    n_chars = len(spec["ans"])
    _text_center(draw, (W2 / 2, 800), f"提示：{n_chars} 个汉字城市名", _font(34), COLORS["muted"])
    return _save_card(img, out_path)


def render_xiehouyu(spec: dict[str, Any], out_path: Path) -> str:
    img, draw = _new_card(COLORS["amber"])
    _text_center(draw, (W2 / 2, 145), "看图猜歇后语", _font(34), COLORS["muted"])
    draw.rounded_rectangle([140, 240, W2 - 140, 660], radius=32, fill=COLORS["amber_soft"], outline=COLORS["amber"], width=6)
    _text_center(draw, (W2 / 2, 410), spec["front"], _font(74 if len(spec["front"]) <= 8 else 58), COLORS["amber"])
    _text_center(draw, (W2 / 2, 550), "——  （ ？ ）", _font(54), COLORS["ink"])
    _text_center(draw, (W2 / 2, 795), "请写出这句歇后语的后半句", _font(34), COLORS["muted"])
    return _save_card(img, out_path)


# ---------------------------------------------------------------------------
# Candidate builder + bank52 exclusion
# ---------------------------------------------------------------------------

def load_exclusions(path: Path | None) -> tuple[set[str], set[str], set[str]]:
    if not path or not path.exists():
        return set(), set(), set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return (
        set(data.get("exact_prompts", [])),
        set(data.get("picture_prompts", [])),
        set(data.get("picture_answers", [])),
    )


def build_prompt_for_archetype(archetype: str, ans: str, rng: random.Random) -> str:
    if archetype == "number_equation_idiom":
        return rng.choice([
            "[PICTURE]\n根据图片里的符号、数字或文字猜一个四字中文成语。只输出一个成语，不要解释。",
            "[PICTURE]\n看图猜一个四字成语。只输出一个成语，不要解释。",
        ])
    if archetype == "layout_typo_idiom":
        return rng.choice([
            "[PICTURE]\n看图猜一个四字成语。只输出一个成语，不要解释。",
            "[PICTURE]\n根据图中文字排版、大小或视觉线索猜一个四字中文成语。只输出成语，不要解释。",
        ])
    if archetype == "city_compass_puzzle":
        n = len(ans)
        return f"[PICTURE]\n看图猜一个中国城市名（{n}个汉字）。只输出城市名，不要解释。"
    return "[PICTURE]\n看图猜一个歇后语的后半句。只输出后半句，不要解释。"


def expand_idioms_via_llm(base_url: str, model: str, existing_norm: set[str], excl_ans: set[str], count: int = 180) -> list[dict[str, Any]]:
    """Ask qwen4-35b-a3b (text only) for extra clean numeric/visual idiom rebuses."""
    extra: list[dict[str, Any]] = []
    prompts = [
        ("number_equation_idiom", "请给出 40 个可以用简洁数字/算式/比例/符号表达的四字中文成语谜题，返回 JSON：{\"items\":[{\"ans\":\"四字成语\",\"display\":\"简洁算式或符号串\",\"sub\":\"不超过10字的视觉提示\"}]}。不要解释。"),
        ("layout_typo_idiom", "请给出 40 个适合用经典典故关键词或文字对比表达的四字中文成语谜题，返回 JSON：{\"items\":[{\"ans\":\"四字成语\",\"text_top\":\"简短核心意象词\",\"text_bot\":\"不超过8字的提示语\"}]}。不要解释。"),
        ("xiehouyu_panel", "请给出 40 个最经典、广为人知的中国歇后语（避免冷门），返回 JSON：{\"items\":[{\"front\":\"前半句\",\"ans\":\"规范后半句\"}]}。不要解释。"),
    ]
    for arch, q in prompts:
        for round_i in range(2):
            try:
                body = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "只输出合法 JSON 对象，不要其他内容。"},
                        {"role": "user", "content": q + f" (批次 {round_i+1})"},
                    ],
                    "temperature": 0.9,
                    "max_tokens": 1800,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"].get("content") or ""
                txt = _THINK_RE.sub("", txt).strip()
                m = re.search(r"```(?:json)?\s*\r?\n(.*?)```", txt, flags=re.DOTALL)
                if m:
                    txt = m.group(1).strip()
                i, j = txt.find("{"), txt.rfind("}")
                obj = json.loads(txt[i : j + 1])
                for it in obj.get("items", []):
                    ans = str(it.get("ans", "")).strip()
                    na = norm_text(ans)
                    if not na or na in existing_norm or na in excl_ans:
                        continue
                    if arch in ("number_equation_idiom", "layout_typo_idiom") and len(na) != 4:
                        continue
                    existing_norm.add(na)
                    item = {"archetype": arch, **it}
                    if arch == "layout_typo_idiom":
                        item["mode"] = "label_card"
                    extra.append(item)
            except Exception as exc:
                print(f"[PIC-EXPAND] {arch} round={round_i} err={exc}", flush=True)
    return extra[:count]


def generate_all(
    *,
    root_dir: Path,
    specs_out: Path,
    exclusion_json: Path | None,
    seed: int,
    expand_llm: bool,
    base_url: str,
    model: str,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    excl_exact, excl_prompts, excl_ans = load_exclusions(exclusion_json)

    candidates: list[dict[str, Any]] = []
    seen_ans: set[str] = set()
    leak_filtered = 0

    def _add(arch: str, it: dict[str, Any]) -> None:
        nonlocal leak_filtered
        ans = str(it.get("ans", "")).strip()
        na = norm_text(ans)
        if not na:
            return
        if na in excl_ans:
            leak_filtered += 1
            return
        if na in seen_ans:
            return
        seen_ans.add(na)
        candidates.append({"archetype": arch, **it})

    for it in NUMBER_IDIOM_SEEDS:
        _add("number_equation_idiom", it)
    for it in LAYOUT_IDIOM_SEEDS:
        _add("layout_typo_idiom", it)
    for it in CITY_SEEDS:
        _add("city_compass_puzzle", it)
    for it in XIEHOUYU_SEEDS:
        _add("xiehouyu_panel", it)

    if expand_llm:
        extra = expand_idioms_via_llm(base_url, model, seen_ans, excl_ans, count=220)
        candidates.extend(extra)

    rng.shuffle(candidates)
    img_dir = root_dir / "images/v4/picture"
    img_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        arch = c["archetype"]
        ans = str(c["ans"]).strip()
        prompt = build_prompt_for_archetype(arch, ans, rng)
        if norm_sha256(prompt) in excl_exact or norm_text(prompt) in excl_prompts:
            leak_filtered += 1
            continue
        fname = f"v4_pic_{idx:04d}.png"
        out_path = img_dir / fname
        if arch == "number_equation_idiom":
            sha = render_number_idiom(c, out_path)
        elif arch == "layout_typo_idiom":
            sha = render_layout_idiom(c, out_path)
        elif arch == "city_compass_puzzle":
            sha = render_city_puzzle(c, out_path)
        else:
            sha = render_xiehouyu(c, out_path)

        specs.append({
            "id": f"v4_pic_{idx:04d}",
            "archetype": arch,
            "ans": ans,
            "prompt": prompt,
            "image_rel": f"images/v4/picture/{fname}",
            "image_sha256": sha,
            "seed": seed,
            "raw_spec": c,
        })

    specs_out.parent.mkdir(parents=True, exist_ok=True)
    specs_out.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PIC-GEN] generated {len(specs)} PNGs (leak_filtered={leak_filtered}) -> {specs_out}",
        flush=True,
    )
    return specs


# ---------------------------------------------------------------------------
# Sequential Visual Solvability Gate (MAX_WORKERS=1)
# ---------------------------------------------------------------------------

def call_vision_solve(base_url: str, model: str, img_path: Path, prompt: str, timeout_s: float = 60.0) -> str:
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
        "max_tokens": 512,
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


def clean_pred(text: str) -> str:
    s = _THINK_RE.sub("", text or "").strip()
    s = re.sub(r"^(?:答案|谜底)[:：]?\s*", "", s)
    s = s.splitlines()[0].strip() if s else ""
    s = s.strip(" \t\r\n。！？.!?,，、；;：:\"'“”‘’（）()【】[]")
    return s


def verify_specs(
    specs: list[dict[str, Any]],
    *,
    root_dir: Path,
    base_url: str,
    model: str,
    output_jsonl: Path,
    stats_out: Path,
    limit: int = 0,
    wall_time_s: float = 900.0,
    seed: int = 20261223,
) -> dict[str, Any]:
    rng = random.Random(seed)
    subset = specs[:limit] if limit > 0 else specs
    t0 = time.perf_counter()
    deadline = t0 + wall_time_s

    tried = 0
    matched = 0
    emitted = 0
    arch_tried: Counter[str] = Counter()
    arch_match: Counter[str] = Counter()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fh = output_jsonl.open("w", encoding="utf-8")
    try:
        for i, sp in enumerate(subset):
            if time.perf_counter() >= deadline:
                print(f"[PIC-VER] wall-time cap reached at {i}/{len(subset)}", flush=True)
                break
            arch = sp["archetype"]
            img_path = root_dir / sp["image_rel"]
            tried += 1
            arch_tried[arch] += 1
            try:
                raw = call_vision_solve(base_url, model, img_path, sp["prompt"])
                pred = clean_pred(raw)
            except Exception:
                continue

            if norm_text(pred) == norm_text(sp["ans"]):
                matched += 1
                arch_match[arch] += 1
                meta = {
                    "source": "v4_picture_rebus",
                    "archetype": arch,
                    "image_sha256": sp["image_sha256"],
                    "seed": sp["seed"],
                    "visual_verified": True,
                }
                row = {
                    "id": sp["id"],
                    "kind": "picture",
                    "prefix": "[PICTURE]",
                    "image": sp["image_rel"],
                    "prompt": sp["prompt"],
                    "target": sp["ans"],
                    "meta": meta,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                emitted += 1
                # 30% extra `首字提示：<first_char>` row matching live PK help mode
                if len(sp["ans"]) >= 2 and rng.random() < 0.30:
                    first_ch = sp["ans"][0]
                    hint_prompt = sp["prompt"].rstrip() + f"\n首字提示：{first_ch}"
                    hint_row = {
                        "id": f"{sp['id']}_hint",
                        "kind": "picture",
                        "prefix": "[PICTURE]",
                        "image": sp["image_rel"],
                        "prompt": hint_prompt,
                        "target": sp["ans"],
                        "meta": {**meta, "help_mode": "first_char_hint"},
                    }
                    fh.write(json.dumps(hint_row, ensure_ascii=False) + "\n")
                    emitted += 1
                fh.flush()

            if (i + 1) % 20 == 0 or (i + 1) == len(subset):
                el = time.perf_counter() - t0
                print(
                    f"[PIC-VER] {i+1}/{len(subset)} match={matched} "
                    f"({matched/max(1,tried):.1%}) emitted={emitted} elapsed={el:.0f}s",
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
        for a in sorted(arch_tried)
    }
    stats = {
        "factory": "synth_v4_picture_rebus",
        "tried": tried,
        "matched": matched,
        "emitted_rows": emitted,
        "solvability_rate": round(matched / max(1, tried), 4),
        "elapsed_s": round(elapsed_s, 2),
        "archetype_rates": arch_rates,
        "output": str(output_jsonl),
    }
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "verify"], required=True)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--root-dir", type=Path, default=Path("/tmp/lmfs_v4_factory"))
    ap.add_argument("--specs", type=Path, default=Path("/tmp/lmfs_v4_factory/v4_picture_specs.json"))
    ap.add_argument("--exclusion-json", type=Path, default=None)
    ap.add_argument("--expand-llm", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("/tmp/lmfs_v4_factory/v4_picture_rebus.jsonl"))
    ap.add_argument("--stats-out", type=Path, default=Path("/tmp/lmfs_v4_factory/v4_picture_stats.json"))
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wall-time-s", type=float, default=900.0)
    args = ap.parse_args()

    if args.mode == "generate":
        generate_all(
            root_dir=args.root_dir,
            specs_out=args.specs,
            exclusion_json=args.exclusion_json,
            seed=args.seed,
            expand_llm=args.expand_llm,
            base_url=args.base_url,
            model=args.model,
        )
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
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
