# LMFS 2026 · V9 Final · 2026-12-26 CST

唯一冠军为 W66 Surgical，部署目录为 `lmfs-final-gpu:/ai/lmfs2026/gjzwzh/v8/runtime_v9_final/`。Dev 28 双种子均分 **112.142857/160**，高于选择线 111.70，较 W45 实际均分提升 0.446429。未接入比赛裁判。

## Official A800 · Dev 28

各科为每 56 题答对数。均值行平均 6101 和 6102 的成绩与各轮 P95，显存取最大采样值。V7 仅有 6101 对照。并发均为 4。

|版本|种子|ARC|Picture|Poem|Riddle|Math|Code|Cast|分数 /160|P95 秒|MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|V7|6101|25|36|52|29|32|48|30|103.928571|7.652|17130|
|V8 RC1|均值|26|45.5|51.5|30|34.5|48.5|32|110.089286|9.362|17130|
|V9 W45|均值|26|45.5|52|30|35.5|50|32.5|111.696429|5.878|16778|
|V9 W65|均值|28|42|52|28|35|48.5|32|109.196429|6.028|16750|
|W66|6101|29|45|52|30|36|50|32|112.500000|5.931|16778|
|W66|6102|28|45|52|30|35|50|32|111.785714|5.962|16778|
|**V9 Final**|均值|28.5|45|52|30|35.5|50|32|**112.142857**|5.947|16778|

每轮 448 个唯一 Dev 请求，含 392 个计分题和 56 个 Object（两轮均 2/56，不计入上表）。两轮 Calib、Locked Holdout、超时、空输出和 HTTP 400 均为 0。历史数据见 [W45](reports/v9_w45_a800_tta.md) 和 [W65](reports/v9_w65_champion_a800.md)。

## 回归原因与修复

W45、W65 均通过 pic3 加载 picture_v3_delta_r128，Picture 和 Riddle 路由一致。W65 的 go.sh 遗漏了 W45 selected.env 的显式关闭项。V9_DEFAULT=1 时，harness/v9.py 的 enabled() 对缺省值返回真。PIC_LEN_CHECK 改写图片提示并施加长度正则，RIDDLE_COT 改动复核条件及提示，CODE_DOCTEST 也随之开启。W65 同时改变了代码和 max-loras，无法按开关独立归因。

按 ID 对齐两轮，W65 在两个种子上均丢失 Picture 22-04、23-03、31-03、49-03，6101 额外答对 19-04。Riddle 均丢失 24-07、49-07，6102 首答全部一致，复核后 4 条终答改变。W66 恢复 W45 的显式配置和 max-loras 4，校验 W45 快照后仅新增 harness/arc_turbo.py 并替换 harness/arc_search.py 的 CPU 求解分支。相较 W45，ARC 平均多答对 2.5 题，Picture 与 Cast 各少 0.5 题，Riddle 和 Code 持平。

## 20Q 与实战

沿用 [W30 Adaptive-Tempo](reports/w30_l40_gpu0_wave2d.md) 的 V8_OBJECT_COMP 和 V8_OBJECT_ADAPTIVE。历史 L40 测试覆盖 48 目标 × 双席 × 两类对手，V7 为 32 胜 121 平 39 负，Adaptive 为 41 胜 132 平 19 负，净胜从 −7 升至 +22，超时与不当动作均为 0。修订时复用过这些目标，该结果仅作历史策略证据。本轮 A800 实战另见下表。

比赛采用原版 practice.pk.Game 和 dispatch、真实 lmfs.v1 WebSocket、常驻 connect_agent.py 与脚本对手。三局复用 16 道合成题，每科两道，预览 2 秒，默认抢答、答题及求助时限。自定义参考答案判分，代码使用 practice.checks。结果仅适用于该模拟赛。

初始流式预检未保留读取器，第二档活跃数断言失败。初始网络监测遇到权限错误，改用账号级 TCP 表，发现非回环内部监听，未观察到非回环已建立连接。最终服务固定 VLLM_HOST_IP=127.0.0.1、GLOO_SOCKET_IFNAME=lo、NCCL_SOCKET_IFNAME=lo。旧版模拟题三局 50–55、50–55、75–30，均有 Q11、Q14 超时，证据在 reports/w66/malformed/。Code 缺末行签名，Cast 缺九项菜单，诗词每处四个空位却要求五字。修复后检查解析器，诗词对双方接受正确补句或完整复原，保持对手、时限及冻结代码不变。

|场次|V9 对脚本|完成题数|V9 成功抢答|Buzz P95 ms|
|---|---:|---:|---:|---:|
|1|135–25|16|13|1.7193|
|2|110–50|16|13|1.5844|
|3|155–30|16|14|1.5801|

**3 胜 0 负**。从 game0–2.json 的裁判时间戳重算，从 buzz_open 到接受 A 队 buzz，合并 40 次成功抢答，最近秩 P95 **1.5844 ms**。非预期掉线、超时、协议错误、HTTP 4xx/5xx 均为 0。局间正常关闭并重新握手。第二局 Q15 的“它是生物吗？”被简化判分器判为 inappropriate，属于 20Q 合法判分，已计入比分。远端 practice/pk.py 与本地原件哈希相同。

## 合规与清理

- [x] 官方 A800 仅 CUDA_VISIBLE_DEVICES=0，使用 activate_v8.sh 的独立 vLLM 0.35.0，BF16，8192 上下文，利用率 0.21，--no-enable-prefix-caching，日志确认 CUDA 图捕获。未改共享环境、V5–V7、V8 RC1 runtime/ 或 start_v8_*.sh。
- [x] GPU 0 使用 nvidia-smi 按 /proc 属主汇总 gjzwzh 进程。Dev 3,201 个样本峰值 16,778 MiB，正式对战 878 个样本峰值 16,032 MiB。全程采样最大 17.593 GB，低于十进制 20 GB。
- [x] 正式验收 IPv4 监听与已建立连接合计 11,486 条采样记录，其中已建立 4,241 条，均为 127.0.0.1。IPv6 未采到监听或已建立连接。采样无法排除间隔内的瞬时连接。没有连接真实裁判。
- [x] 赛前、赛后分别确认 1/2/4 路流活跃后取消，running 和 waiting 均归零。清空耗时分别为 122/122/122 和 123/8/126 ms，24/24 次复用成功，未见槽位泄漏。
- [x] 21:25:58 CST 服务停止。Python resource_tracker 提示一个信号量待清理。21:26:40 复核仅剩当前检查会话，gjzwzh 在 GPU 0 占用 0 MiB，其他用户未动。临时 Dev 目录已移除。

远端证据位于 v8/reports/w66/，包括 status、p1/p2、primary.csv、verify、accept、arena.py、arena.log、game0–2.json、cancel.log、post.log、live.csv、live.log、tcp 和 tcp6。pilot/ 与 malformed/ 保留预检及旧题面记录。

## 启动、核验与回退

在 37563 的 /ai/lmfs2026/gjzwzh/v8 目录操作。两份 [启动脚本](deploy_37563/) 已镜像，均通过 bash -n。先将 [SHA-256 清单](LMFS_V9_FINAL_SHA256SUMS.txt) 与服务端 reports/w66/ 下的同名文件比对。65 项覆盖 base_mb 全部配置与权重、两套 LoRA、51 个运行时文件、激活脚本和两份启动脚本。

```bash
cd /ai/lmfs2026/gjzwzh/v8
sha256sum -c reports/w66/LMFS_V9_FINAL_SHA256SUMS.txt
./start_v9_server.sh
```

服务就绪后在第二个终端启动智能体。JUDGE_PORT 指向本机已启动的 lmfs.v1 模拟裁判，默认 8080，验收由 arena.py 动态分配。模型端口默认 28635，两端可同步设置 V9_PORT。智能体使用 W37 主动抢答配置，无 --wait，裁判地址固定为 127.0.0.1。未提供外部裁判连接。

```bash
cd /ai/lmfs2026/gjzwzh/v8
JUDGE_PORT=8080 ./start_v9_agent.sh
```

结束时先停智能体再停服务。回退须先释放 V9 端口与 GPU 0，在新终端使用原 V8 RC1 启动文件。旧脚本默认地址不同，必须明确覆盖为回环。

```bash
cd /ai/lmfs2026/gjzwzh/v8
VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo bash start_v8_server.sh
# 另一终端，同一目录
JUDGE_IP=127.0.0.1 JUDGE_PORT=8080 bash start_v8_agent.sh
```
