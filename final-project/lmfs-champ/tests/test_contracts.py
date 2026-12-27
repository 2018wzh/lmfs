import base64
import json
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from contracts import prompt_protocol as p
from contracts import lora_spec as lora
from contracts.build_split_manifest import load_groups, source_paths
from contracts.validate_dataset import load_eval_fingerprints, validate_record

MANIFEST = json.loads((PROJECT/"contracts/split_manifest.json").read_text(encoding="utf8"))
GROUPS = load_groups(MANIFEST,*source_paths())
CARDS = [(id_,card) for group in GROUPS.values() for id_,card in group]


@pytest.mark.parametrize("id_,card", CARDS, ids=[i for i,_ in CARDS])
def test_real_card(id_,card):
    kind, prompt = card["kind"],card["prompt"]
    assert kind in p.VALID_KINDS and prompt and card["reference"]
    if kind == "poem":
        full = card["reference"].split("完整原文\n",1)[1]
        for variant in (prompt,card["hint"]):
            skeleton = p.extract_poem_skeleton(variant)
            body = "\n".join(skeleton.body_lines)
            assert len(body) == len(full)
            missing = "".join(y for x,y in zip(body,full) if x in p.UNDERSCORE_CHARS)
            assert p.reconstruct_poem(variant,missing) == full
            assert p.reconstruct_poem(p.build_poem_prompt(variant),missing) == full
    elif kind == "arc":
        matrices = re.findall(r"\[\s*\[[\d,\s\[\]]+\]\s*\]",prompt)
        assert matrices
        for raw in matrices+[card["reference"]]:
            grid = json.loads(raw)
            assert p.compact_to_grid(p.grid_to_compact(grid)) == grid
        assert p.build_arc_grid_prompt(prompt).startswith("[GRID]")
        assert p.build_arc_program_prompt(prompt).startswith("[PROGRAM]")
    elif kind == "cast":
        names = p.parse_cast_candidates(prompt)
        assert len(names) == len(set(names)) == 9
        built = p.build_cast_prompt(prompt)
        assert p.parse_cast_candidates(built) == names
        assert built.endswith(p.ANSWER_TRIGGER)
        assert p.build_pick_prompt(prompt).endswith(p.ANSWER_TRIGGER)
    elif kind == "math":
        assert p.build_math_choice_prompt(prompt,card["hint"]).endswith(p.ANSWER_TRIGGER)
        calc_prompt = p.build_math_calc_prompt(prompt)
        assert calc_prompt.startswith("[CALC]\n")
        assert calc_prompt.endswith("只输出代码。")
        assert p.ANSWER_TRIGGER not in calc_prompt
    elif kind in ("code","riddle","picture"):
        assert getattr(p,"build_"+kind+"_prompt")(prompt).startswith(p.PREFIXES[kind])


@pytest.fixture(scope="module")
def fingerprints():
    return load_eval_fingerprints()


def check(rec,tmp_path, fingerprints):
    ph, ih, ng = fingerprints
    return validate_record(rec,1,tmp_path,ph,ng,set(),set(),eval_image_hashes=ih)


def test_validator(tmp_path,fingerprints):
    Image.new("RGB",(3,3),"purple").save(tmp_path/"fresh.png")
    rec = dict(id="fresh",kind="cast",prefix="[CAST]",image="fresh.png",
               prompt=p.build_cast_prompt("九宫格新题",list("甲乙丙丁戊己庚辛壬")),target="A")
    assert check(rec,tmp_path,fingerprints)==[]
    for update in ({"target":"A "},{"target":"AA"},{"target":"\nA"},{"prompt":rec["prompt"]+" "},{"prompt":rec["prompt"]+"\n"}):
        assert check(rec|update,tmp_path,fingerprints)
    for prefix,kind,target,prompt in [
        ("[PICK]","cast","1",p.build_pick_prompt("选择特殊未揭开的格。")),
        ("[CHOICE]","math","D",p.build_math_choice_prompt("新题独有的选项内容"))]:
        valid=rec|dict(prefix=prefix,kind=kind,target=target,prompt=prompt)
        assert check(valid,tmp_path,fingerprints)==[]
        assert check(valid|{"target":target+"\n"},tmp_path,fingerprints)
        assert check(valid|{"prompt":prompt+" "},tmp_path,fingerprints)


@pytest.mark.parametrize("split",list(GROUPS))
def test_leakage(split,tmp_path,fingerprints):
    _,card = next((i,c) for i,c in GROUPS[split] if c["kind"]=="riddle")
    rec=dict(id="leak",kind="riddle",prefix="[RIDDLE]",image="",prompt=p.build_riddle_prompt(card["prompt"]),target="test")
    assert any("LEAKAGE" in e for e in check(rec,tmp_path,fingerprints))
    rec["prompt"] += " 补充一些额外说明。"
    assert any("LEAKAGE" in e for e in check(rec,tmp_path,fingerprints))


def test_image_leak(tmp_path,fingerprints):
    _,card=next((i,c) for i,c in GROUPS["official_dev"] if c["kind"]=="cast")
    data=base64.b64decode(card["image"].split(",",1)[1])
    (tmp_path/"copy.png").write_bytes(data)
    rec=dict(id="leak",kind="cast",prefix="[CAST]",image="copy.png",prompt=p.build_cast_prompt("fresh",list("甲乙丙丁戊己庚辛壬")),target="A")
    assert any("IMAGE LEAKAGE" in e for e in check(rec,tmp_path,fingerprints))


def test_frozen_lora():
    audit=json.loads((PROJECT/"reports/gate1_env_audit.json").read_text(encoding="utf8"))
    modules=audit["qwen"]["runtime_modules"]
    def count(pattern):
        return sum(m["count"] for name,m in modules.items() if m["type"]=="Linear" and
                    any(re.fullmatch(pattern,name.replace("{i}",str(i))) for i in range(32)))
    # Runtime patterns aggregate repeated blocks. ViT matches four of 24 blocks.
    assert count(lora.LANGUAGE_LORA_PATTERN)==200
    assert sum(bool(re.fullmatch(lora.VIT_LORA_PATTERN,n.replace("{i}",str(i))))
               for n in modules for i in range(24))==16
    assert sum(bool(re.fullmatch(lora.PROJECTOR_LORA_PATTERN,n)) for n in modules)==2


@pytest.mark.parametrize("bad",["[[10]]","[[1.5]]","[[true]]","[[\"1\"]]","12\n3"])
def test_invalid_grid(bad):
    with pytest.raises(ValueError):
        p.compact_to_grid(bad)

def test_label_boundary_contract():
    class Tokenizer:
        def encode(self,text,add_special_tokens=False):
            assert not add_special_tokens
            return [ord(c) for c in text]
    tokenizer=Tokenizer()
    p.assert_label_boundary(tokenizer,"题目"+p.ANSWER_TRIGGER,("A",),(65,))
    for bad in ("题目"+p.ANSWER_TRIGGER+" ","题目"+p.ANSWER_TRIGGER+"\n"):
        with pytest.raises(AssertionError):
            p.assert_label_boundary(tokenizer,bad,("A",),(65,))
    with pytest.raises(AssertionError):
        p.assert_label_boundary(tokenizer,p.ANSWER_TRIGGER,("A",),(32,))
    class BoundaryMergeTokenizer(Tokenizer):
        def encode(self,text,add_special_tokens=False):
            if text.endswith(p.ANSWER_TRIGGER+"A"):
                return [999]
            return super().encode(text,add_special_tokens)
    with pytest.raises(AssertionError):
        p.assert_label_boundary(BoundaryMergeTokenizer(),p.ANSWER_TRIGGER,("A",),(65,))


def test_manifest_fail_closed(tmp_path):
    manifest_path=tmp_path/"split_manifest.json"
    manifest_path.write_text(json.dumps(MANIFEST|{"bank_sha256":dict.fromkeys(MANIFEST["bank_sha256"],"wrong"),"remote_bank_sha256":dict.fromkeys(MANIFEST["remote_bank_sha256"],"wrong")}),encoding="utf8")
    with pytest.raises(ValueError,match="SHA256 mismatch"):
        load_eval_fingerprints(manifest_path)

def test_seeded_split_and_rebuild(tmp_path):
    import hashlib
    import random
    import subprocess
    ids=[f"{n:02d}" for n in range(1,53)]
    random.Random(20261221).shuffle(ids)
    assert MANIFEST["splits"] == {"dev":sorted(ids[:28]),"calib":sorted(ids[28:40]),"locked_holdout":sorted(ids[40:])}
    original=(PROJECT/"contracts/split_manifest.json").read_bytes()
    out=tmp_path/"split_manifest.json"
    out.write_bytes(original)
    subprocess.run([sys.executable,str(PROJECT/"contracts/build_split_manifest.py"),"--out",str(out),"--audit-out",str(tmp_path/"audit.json")],check=True,capture_output=True)
    assert hashlib.sha256(out.read_bytes()).digest()==hashlib.sha256(original).digest()

def test_object_entity_and_template(tmp_path,fingerprints):
    from contracts.validate_dataset import object_private_text
    _,card=next((i,c) for i,c in GROUPS["official_dev"] if c["kind"]=="object")
    target=card["reference"].split("。",1)[0].split("/")[0].strip()
    shared="[GUESS]\n"+card["prompt"]
    assert object_private_text(shared)== ""
    record=dict(id="fresh-object",kind="object",prefix="[GUESS]",image="",prompt=shared,
                target="极光观测机器人",target_entity="极光观测机器人")
    assert check(record,tmp_path,fingerprints)==[]
    assert any("ENTITY LEAKAGE" in x for x in check(record|{"target_entity":target},tmp_path,fingerprints))
    assert any("ENTITY LEAKAGE" in x for x in check(record|{"target_aliases":[target]},tmp_path,fingerprints))
    no_entity={k:v for k,v in record.items() if k!="target_entity"}
    assert any("requires target_entity" in x for x in check(no_entity,tmp_path,fingerprints))
    assert check(no_entity|{"meta":{"target_entity":"极光观测机器人"}},tmp_path,fingerprints)==[]


def test_object_private_clue(tmp_path,fingerprints):
    from contracts.build_split_manifest import fingerprint
    from contracts.validate_dataset import object_private_text
    ph,ih,ng=fingerprints
    _,card=next((i,c) for i,c in GROUPS["official_dev"] if c["kind"]=="object")
    clue="私有线索：该具体物品的底座刻有独特识别码。"
    rec=dict(id="private",kind="object",prefix="[GUESS]",image="",prompt="[GUESS]\n"+card["prompt"]+"\n"+clue,
             target="独立新目标",target_entity="独立新目标")
    assert any("PRIVATE CLUE LEAKAGE" in x for x in check(rec,tmp_path,(ph,ih,ng+[("synthetic","object_private_exact",{fingerprint(object_private_text(clue))})])))

@pytest.mark.parametrize("raw,expected", [
    ("def f(x):\n    return x+1", "def f(x):\n    return x+1"),
    ("```python\ndef f(x):\n    return x+1\n```", "def f(x):\n    return x+1"),
    ("    return x+1\n", "def f(x):\n    return x+1"),
    ("def f(x):\n    return x+1\nassert f(1)==2\n说明", "def f(x):\n    return x+1"),
])
def test_code_source_contract(raw,expected):
    prompt="实现加一函数。\ndef f(x):"
    built=p.build_code_prompt(prompt)
    assert built.startswith("[CODE]\n实现加一函数。")
    assert "要求实现的函数签名：\ndef f(x):" in built
    assert built.endswith("答案：")
    assert p.extract_code_submission(raw,prompt)==expected
    code, raw_ok, sub_ok = p.extract_code_submission_with_meta(raw, prompt)
    assert code == expected and raw_ok is True and sub_ok is True


def test_code_extractor_never_truncates_broken_body():
    # Regression for R5 03-11 second_highest: positional arg after keyword arg inside body.
    p1 = "返回第二大不同元素。\ndef second_highest(nums):"
    raw1 = (
        "def second_highest(nums):\n"
        "    unique=set(nums)\n"
        "    vals=sorted(unique,key=lambda x:(x,-unique.count(x)),-1)\n"
        "    return vals[1] if len(vals)>1 else None"
    )
    code1, raw_ok1, sub_ok1 = p.extract_code_submission_with_meta(raw1, p1)
    assert raw_ok1 is False and sub_ok1 is False
    assert code1 == raw1  # Full broken body preserved; NEVER truncated to 1-line stub.

    # Regression for R5 37-11 magic_square_test: invalid generator expression inside body.
    p2 = "判断是否为幻方。\ndef magic_square_test(matrix):"
    raw2 = (
        "def magic_square_test(matrix):\n"
        "    n=len(matrix)\n"
        "    target=sum(matrix[0])\n"
        "    if any(sum(row)!=target for row in matrix if len(row)==n else False):\n"
        "        return False\n"
        "    return True"
    )
    code2, raw_ok2, sub_ok2 = p.extract_code_submission_with_meta(raw2, p2)
    assert raw_ok2 is False and sub_ok2 is False
    assert code2 == raw2

