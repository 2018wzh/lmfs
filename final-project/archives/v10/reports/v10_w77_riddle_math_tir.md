# W77 · V10 Riddle + Math TIR · 2026-12-27

**不晋级。** Riddle +9，Math −2，未满足两科均不退步的门槛。未发布适配器或 tar.zst。

| Dev 28 · seed 6101 | 正确 | 最终 P95 (ms) | 空答 | 超时 |
|---|---:|---:|---:|---:|
| Math · base_mb | 23/56 | 7269 | 0 | 0 |
| Math · riddle_math_tir_v10 | 21/56 | 7727 | 0 | 0 |
| Riddle · pic3 | 19/56 | 4988 | 0 | 0 |
| Riddle · riddle_math_tir_v10 | 28/56 | 5454 | 0 | 0 |

- L40 GPU 1，18091，并发 4，同一 runtime_v10，先基线后候选。两组 calib=0、holdout=0、后端错误=0。
- V10_DEFAULT、V10_MATH_CLEAN、V10_RIDDLE_TIR 均为 1。V78_EVIDENCE、V74_NUMERIC、V7_MATH_FACTS、V8_MATH_V2 均为 0。关闭 CPU 规则求解。
- 两份训练集 SHA-256 通过，Riddle 1200 + Math 1500 行，逐行 bank52_leakage_hits=0。打乱后实际训练 1500 行。
- base_mb，BF16，梯度检查点，r=16，α=32，LR 3e-6，cosine，预热 5%，KL 0.25，累积 6，250 步共 1170 s。
- 首末 20 步平均 loss 1.735 → 1.110。PyTorch 峰值分配 10.99 GB、预留 14.93 GB。
- BF16 导出已校验，保留在 /sata/public/zhw/lmfs-v8/w77/exports/riddle_math_tir_v10/。
- 其他用户进程触发候选组退出检查。两组各 112 份提交用原评分器离线复核，基线与在线汇总一致。
- W77 已释放 GPU 1 和 18091，未干预其他用户进程。
