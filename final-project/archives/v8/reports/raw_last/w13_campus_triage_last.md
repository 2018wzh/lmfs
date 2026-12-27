已写入 [w13_campus_triage.md](D:/Workspace/lmfs/lmfs-champ/v8/reports/w13_campus_triage.md)，共 10 行。

- **3090**：`/ai` 不存在，当前用户无权创建，指定路径备份受阻。
- **L40**：两次 SSH 均在 35 秒后超时。Ping 和 TCP 22 正常，但未收到 SSH 握手信息，暂无法确认 OOM 或异常进程。
- **cast_v2**：本地归档及全部 3 个成员 SHA-256 校验通过，远端备份尚未完成。

未终止任何进程，未修改 V5/V6/V7。等待确认是否允许使用 3090 的 `/home/wzh/lmfs-v8/loras` 作为备用目录。

