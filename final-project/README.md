# LMFS 2026 Final Project

**[统一评测与官方 Arena 总报告 (含雷达图与多档位对比图)](archives/v10/reports/V10_UNIFIED_BENCHMARK_AND_ARENA_REPORT.md)**

Start with the [frozen V10 report](lmfs-champ/v8/V10_FINAL.md) and [deployment bundle](lmfs-champ/v8/deploy_37563/).

| Directory | Contents |
| --- | --- |
| [lmfs-champ](lmfs-champ/) | Model development, V10 runtime, tests, adapters and status reports |
| [archives](archives/) | Earlier work and evidence, catalogued in the [archive index](archives/INDEX.md) |
| [datasets](datasets/) | Local training, synthetic, and stress-test data (`external_stress_200/`). See the [data inventory](datasets/DATA_INVENTORY.md) |
| [final-bench](final-bench/) | Official benchmark and supporting tools |
| [final-project-arena](final-project-arena/) | Arena project |

The seven former dataset paths under lmfs-champ are Windows junctions. Use datasets/ for backups and counting. The v8/tmp_mb junction points into archives/v8/work/tmp_mb. These junctions use absolute paths and need retargeting if this tree moves again.
