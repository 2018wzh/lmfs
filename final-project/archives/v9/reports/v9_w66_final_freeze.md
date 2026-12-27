# W66 · V9 Final · 2026-12-26 CST

唯一冠军 **Surgical runtime_v9_final**。详见 [V9_FINAL.md](../V9_FINAL.md) 和 [LMFS_V9_FINAL_SHA256SUMS.txt](../LMFS_V9_FINAL_SHA256SUMS.txt)。
- W65 路由正确，但遗漏 W45 显式关闭项，默认启用图片长度限制、谜语复核和 Code doctest 等。恢复 W45 快照与配置，仅接入 ARC Turbo。
- 官方 A800 GPU 0，Dev 6101/6102 并发 4 得 112.500000 / 111.785714，均分 112.142857 > 111.70。
- ARC/Picture/Poem/Riddle/Math/Code/Cast 均值 28.5/45/52/30/35.5/50/32。896 条，超时、空输出、HTTP 400、Calib、Holdout 均为 0。
- 修正模拟题格式后 lmfs.v1 回环三胜 135–25、110–50、155–30，40 次抢答 P95 1.5844 ms。无异常断线、超时或协议错误。Q15 有一次 inappropriate 判分。
- 旧题面三局共 6 次超时，预检曾出现非回环监听，均单独留档。最终 TCP 采样仅回环，24 次槽位复用通过。未接真实裁判。
- 65 项 SHA-256 通过，两份启动脚本 bash -n 通过且本地镜像一致。显存峰值 16,778 MiB。退出有信号量警告，21:26 CST 复核账号 GPU 0 为 0 MiB。
- 证据位于 lmfs-final-gpu:/ai/lmfs2026/gjzwzh/v8/reports/w66/。
