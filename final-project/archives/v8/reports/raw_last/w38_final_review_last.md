**V8 RC1 文件冻结完成，正式放行仍有两项缺口。**

### 交付文件

- [V8_FINAL.md](./lmfs-champ/v8/V8_FINAL.md)
- [LMFS_V8_FINAL_SHA256SUMS.txt](./lmfs-champ/v8/LMFS_V8_FINAL_SHA256SUMS.txt)
- [start_v8_server.sh](./lmfs-champ/v8/deploy_37563/start_v8_server.sh)
- [start_v8_agent.sh](./lmfs-champ/v8/deploy_37563/start_v8_agent.sh)

两个脚本均已安装到官方 A800，完成 `chmod +x`、`bash -n` 和本地镜像哈希核验。

### 核查结果

| 项目 | 结果 |
|---|---|
| A800 RC1 双种子均分 | **110.09** |
| 6101 同条件提升 | **+7.14** |
| 本地 pytest | **269/269 PASS** |
| SHA-256 清单 | 8/8 |
| Runtime 三方一致性 | 49/49 |
| L40 V5 / V6 | 11/11、34/34 |
| L40 GPU 0/1 | 各 17 MiB，空闲 RAM 182 GiB |
| A800 gjzwzh GPU 占用 | 0 MiB |
| V7 完整回退 | **未通过核验** |

**放行缺口**

1. L40 指定的 V7 目录不存在，扩大范围复查超时。本地 V7 证据包随附的 41 项全部通过，但缺少权重等 7 项。
2. RC1 稳定题为 237/244、235/244，且缺少同机 V7 6102 对照，未满足原计划的全部放行条件。

报告已明确记录这些缺口、逐项兑现情况和回退步骤。

未启动服务器，未连接正式裁判，未自动提交，未修改冻结目录或 `/opt/shared-vllm`。