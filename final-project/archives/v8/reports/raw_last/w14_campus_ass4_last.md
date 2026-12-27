**Worker-14 完成，`cast_v2` 已上传、解压并通过 SHA-256 校验。**

| 项目 | 实测结果 |
|---|---|
| 可用 SSH 别名 | `lmfs-ass4-wzhgjz`，经 N100 |
| 存储路径 | `/ai/lmfs2026/wzhgjz/v8/` |
| 存储空间 | 2 TiB，剩余 164 GiB |
| CPU / RAM | Xeon Platinum 8558，192 线程，256 GiB |
| GPU | 4 × H800 PCIe 80GB |
| 文件校验 | TAR 一致，内部 3/3 文件通过 |
| L40 TCP/22 | 可达，未登录 |

原指定路径 `/ai/data` 无权创建，因此使用已验证可写的账户目录。SSH 配置仅追加，原有主机未修改。服务器缺少 `nc`，使用等效的 TCP 探测。

[查看完整报告（11 行）](file:///D:/Workspace/lmfs/lmfs-champ/v8/reports/w14_campus_ass4.md)