# Local data inventory

Training and synthetic data must exclude protected splits (**Calib=0, Holdout=0**). This is the isolation requirement. The relocation checked filesystem metadata only and did not audit individual samples. The official benchmark is separate from training.

| Folder | Version | Files | MB | Contents and purpose |
| --- | --- | ---: | ---: | --- |
| [v1-v7_legacy](v1-v7_legacy/) | V1–V7 | 774 | 32.34 | Legacy raw collection under v4_raw |
| [v8_data](v8_data/) | V8 | 4 | 0.79 | Admitted teammate data |
| [v8_data_gen_v2](v8_data_gen_v2/) | V8 | 3,025 | 177.64 | Generated task examples, images, manifest and checksums |
| [v8_data_prep](v8_data_prep/) | V8 | 45,360 | 2183.03 | Sources, intermediate and encoded data, pilot runs, audits, reviews and releases |
| [v9_gpt_cot](v9_gpt_cot/) | V9 | 7 | 5.26 | GPT reasoning examples for ARC, code, math and riddles |
| [v9_strong](v9_strong/) | V9 | 4 | 5.85 | Math schema, reverse poetry and riddle examples |
| [v10_sft](v10_sft/) | V10 | 4 | 5.66 | Supervised fine-tuning examples for ARC sizing, fractions and riddles |
| [external_stress_200](external_stress_200/) | V10 / W102 | 8 | 0.80 | Zero-leak synthetic stress tests: `ARC-200` (16 rule families) and `Code-200` (10 algorithmic families) with generators & refs (`Calib=0, Holdout=0`) |
| [../final-bench/](../final-bench/) | Official | 304 | 48.38 | Evaluation data, tools and results. Excluded from training |

Counts include all files recursively, including hidden files and supporting artifacts. MB uses 1,000,000 logical bytes. Compatibility junctions under lmfs-champ are excluded.
