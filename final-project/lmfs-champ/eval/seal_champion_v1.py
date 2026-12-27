"""Seal /data/lmfs2026/wzhgjz/final_project/champion_v1/ ready-to-submit snapshot."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/data/lmfs2026/wzhgjz/final_project")
CHAMP = ROOT / "champion_v1"
SNAP = CHAMP / "harness_snapshot"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    CHAMP.mkdir(parents=True, exist_ok=True)
    if SNAP.exists():
        shutil.rmtree(SNAP)
    SNAP.mkdir(parents=True)

    # 1. Symlink merged_model -> ../runs/w6_v1_r128/merged_epoch2_s060
    mm = CHAMP / "merged_model"
    if mm.is_symlink() or mm.exists():
        mm.unlink()
    mm.symlink_to("../runs/w6_v1_r128/merged_epoch2_s060")
    assert (mm / "model.safetensors").exists() and (mm / "config.json").exists(), "Missing merged_model files"

    # 2. Copy exact harness snapshot
    files_to_copy = [
        "contracts/prompt_protocol.py",
        "serving/backend.py",
        "serving/launch_vllm.py",
        "serving/raw_image_template.jinja",
        "harness/sandbox.py",
        "harness/session.py",
        "harness/solvers.py",
        "harness/arc_search.py",
        "harness/pk_server.py",
    ]
    for rel in files_to_copy:
        dst = SNAP / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    # 3. engine_config.json
    vllm_ver = "0.35.0"
    try:
        vllm_ver = subprocess.check_output(
            [str(ROOT / ".venv-vllm/bin/python"), "-c", "import vllm; print(vllm.__version__)"],
            text=True,
        ).strip()
    except Exception:
        pass

    engine_cfg = {
        "model_path": "merged_model",
        "source_run": "runs/w6_v1_r128/merged_epoch2_s060",
        "adapter_scale": 0.60,
        "engine": "vllm",
        "vllm_version": vllm_ver,
        "dtype": "bfloat16",
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.80,
        "enable_prefix_caching": False,
        "mm_processor_cache_gb": 0,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
        "chat_template": "harness_snapshot/serving/raw_image_template.jinja",
        "chat_template_content_format": "openai",
        "notes": "A100-safe default gpu_memory_utilization=0.80; Zero-RAG at runtime.",
    }
    (CHAMP / "engine_config.json").write_text(json.dumps(engine_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. evaluation_summary.json
    rehearsal = json.loads((CHAMP / "rehearsal_report.json").read_text(encoding="utf-8"))
    eval_summary = {
        "tag": "dev_reference_only",
        "compliance": {
            "zero_rag_runtime": True,
            "calib_used": 0,
            "locked_holdout_used": 0,
        },
        "champion_model": "runs/w6_v1_r128/merged_epoch2_s060",
        "dev_28_score_ref": {
            "note": "Dev 28 reference peak (V1 Ep2 s=0.60)",
            "total_score_160": 76.25,
        },
        "w7f_math_conflict_policy": {
            "precision_loss_guard": "reject_precision_loss",
            "genuine_valid_calc_conflict": "accept_verified_calc",
        },
        "w7f_live_rehearsal": {
            "banks": rehearsal["banks"],
            "matches_completed": rehearsal["matches_completed"],
            "total_cards_completed": rehearsal["total_cards_completed"],
            "total_paid_helps": rehearsal["total_paid_helps"],
            "total_illegal_actions": rehearsal["total_illegal_actions"],
            "total_timeouts": rehearsal["total_timeouts"],
            "total_crashes": rehearsal["total_crashes"],
            "total_visual_refresh_events": rehearsal["total_visual_refresh_events"],
            "total_opponent_buzz_cancels": rehearsal["total_opponent_buzz_cancels"],
            "all_health_transitions_ok": rehearsal["all_health_transitions_ok"],
            "vllm_startup_s": rehearsal["vllm_startup_s"],
            "gpu4_mib_after_cleanup": rehearsal["gpu4_mib_after_cleanup"],
            "per_match_summary": [
                {
                    "match": m["match"],
                    "bank": m["bank"],
                    "cards_completed": m["cards_completed"],
                    "final_score": m["final_score"],
                    "used_help": m["used_help"],
                    "paid_helps": m["paid_helps"],
                    "illegal_actions": m["illegal_actions"],
                    "timeouts": m["timeouts"],
                    "crashes": m["crashes"],
                    "visual_refresh_events": m["visual_refresh_events"],
                    "opponent_buzz_cancels": m["opponent_buzz_cancels"],
                    "latency_ms": m["latency_ms"],
                    "elapsed_s": m["elapsed_s"],
                }
                for m in rehearsal["matches"]
            ],
        },
    }
    (CHAMP / "evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. manifest.sha256
    hash_targets = sorted(p for p in SNAP.rglob("*") if p.is_file())
    hash_targets += [
        CHAMP / "engine_config.json",
        CHAMP / "evaluation_summary.json",
        mm / "config.json",
        mm / "model.safetensors",
    ]
    lines = [f"{sha256_file(p)}  {p.relative_to(CHAMP).as_posix()}" for p in hash_targets]
    (CHAMP / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SEALED {len(lines)} files in manifest.sha256; vllm={vllm_ver}")


if __name__ == "__main__":
    main()
