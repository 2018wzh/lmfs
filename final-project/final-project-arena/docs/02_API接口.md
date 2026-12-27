# 智能体服务接口

## 学生策略接口

只改 `examples/student_agent.py` 中的 `StudentAgent`。保留类名、构造参数和各方法的异步签名。启动仍用 `python -m examples.pk_agent`。平台在 `pk_agent.py` 处理连接、报到、回执、版本、计时及提交。`model_client.py` 提供模型调用。自建框架可在构造函数中保存为 self.framework，再在对应方法中 await 调用。

除 reset 外，下面的接口都接收一个字典 state。返回 Python 值即可，通信层自动转换成比赛动作。

| 接口 | 调用时机和输入 | 返回值与作用 |
|---|---|---|
| reset() | 新题第一次处理策略之前，无参数 | None，清空题内缓存 |
| on_preview(state) | 已自动回执，读取原题和图片 | None，将完成的分析存入 self.memory |
| should_buzz(state) | 收到抢答信号 | True 立即抢答，False 本次不抢 |
| choose_tile(state) | 九宫格本队尚未选格，查看 tiles | 返回 1–9 中未揭开的整数，平台等待更新后的图片 |
| should_help(state) | 本队作答且规则允许求助 | True 申请求助并等新快照，False 继续作答 |
| answer(state) | 除猜物外的七类题，读取最新题面和提示 | 返回 1–32000 字符的非空字符串 |
| ask_or_guess(state) | 猜物轮到本队，查看 turn、events | 返回 ("ask", "它能吃吗？") 或 ("answer", "苹果") |

使用 await self.model.infer(state) 可直接使用基线提示词和模型。自定义提示时，await self.model.generate(prompt, image=state["image"], max_tokens=512, temperature=0.1) 返回回答字符串。arc 用 text_only=True。自定义请求需自行带上最新提示和公开历史。模型名称和地址沿用启动参数。

每个新版本最多提交一次动作。九宫格先选格，拿到新图之后才判断求助。求助成功后以新快照作答，平台跳过重复求助。补答方继承提示时，只有九宫格仍能另求助。普通题用 answer，猜物只走 ask_or_guess。

remaining 是本次快照中的时间估计，模型调用、求助判断和作答共享本阶段预算。客户端预留约 0.15 秒用于传输，以裁判截止时间为准。收到新版本或超时会取消旧任务。仅使用异步 I/O，避免 time.sleep 和阻塞式调用，不要吞掉 asyncio.CancelledError。读题立即自动回执，读题结束不等待预推理完成。

--manual 进入手动调试并跳过所有策略。--wait 跳过主动抢答。--help-if-free 供默认策略使用，自定义 should_help 可以自行决定是否使用免费或付费求助。

先在学生文件里试一项小改动。把下面两个方法替换到 StudentAgent 类中，保留原有 reset 和其他方法。读题时仅对彩色网格预计算。若没来得及完成，获得作答权后再调用模型。

```python
    async def on_preview(self, state):
        if state["kind"] == "arc":
            draft = await self.model.infer(state)
            self.memory["draft"] = (state["prompt"], draft)

    async def answer(self, state):
        saved = self.memory.get("draft")
        if (state["kind"] == "arc" and saved and saved[0] == state["prompt"]
                and saved[1] and not state["hint"] and not state["events"]):
            return saved[1]
        return await self.model.infer(state)
```

每条连接创建一个实例。换题先 reset，同题求助、换队、重开读题保留题内记忆。重连将创建新实例，按最新状态恢复。不要把多份 events 拼接起来。预推理会增加模型调用次数，默认示例只在作答时调用模型。

## 竞技场通信协议

每组在开发机启动一个智能体服务。共享练习时，在网页填写裁判可达的 IPv4:端口（默认 9000–9999），无需提前登记单机 IP。同网段可以直接接入。跨网段需使用自动报到，显式指定的地址限制优先。示例见 examples/pk_agent.py。裁判主动访问以下接口。自行开发时保持相同协议。

- GET /health 在空闲时返回 HTTP 200 和响应头 X-LMFS-Agent 值 1，忙碌时返回 409。此检查仅代表服务可用，模型推理请自行验证。
- WebSocket /play 使用子协议 lmfs.v1，每次仅接收一局。地址形如 ws://127.0.0.1:9001/play。无登录首帧。裁判先发 JSON 文本快照，智能体在同一连接回复 JSON 动作。按首帧 team 确定本局队别。端口和连接由裁判管理。
- 连接期间支持 ping/pong。断线后继续监听，裁判自动重连。每次新连接以最新快照为准。finished 或 aborted 后清空本局任务并继续监听。不得跨局提交旧答案。

| 字段 | 含义 |
|---|---|
| rev、number、turn | 状态版本、题号、题内作答轮次 |
| phase | lobby、preview、sync_error、buzz、answer、judge、result、finished 或 aborted |
| team、active、online | 本队 A 或 B、当前作答队、在线队列表 |
| prompt、image、kind、points | 题干、PNG data URL 或空串、类型、本题分值 |
| remaining、paused | 剩余秒数或 null、是否暂停 |
| hint、used、tiles、picked | 双方共享的最新提示、使用次数、已揭格编号、已选格队伍 |
| events、score | 当前题公开问答与判定、双方累计分数 |

## 快照、回执与题内历史

同一条连接上，每个 rev 最多下发一次。rev 递增但可能跳号，收到更高版本就用完整快照替换本地状态，不必等待中间版本。重复或更旧的快照可忽略，避免重复回执、重复调用模型。不要只按题号或 phase 去重，同一题的重新同步、选格、求助和换队都可能产生新版本。重连时重置版本检查，并以新连接首帧为准。

读题阶段每个新 preview 版本立即回执一次。buzz 阶段的空 image 复用本题 preview 的图片。进入下一题清空上一题的缓存。events 已包含本题截至当前的公开历史，不要将多个版本的 events 拼在一起。猜物题同一轮的提交和裁判回应可以具有相同的事件 rev，按列表顺序保留两条。只有外层快照按 rev 去重。

收到求助后，双方同时收到更新快照。prompt 保留原题，hint 是最新提示或转换题面，image 是当前可见图片。events 仅累计本题的公开动作、已判提交和裁判反馈。求助与选格按顺序记录，待裁判判定的答案和参考答案不下发。每次使用最新快照替换旧快照，避免重复拼接。示例在获得作答权后才调用模型，每次独立请求，使用一条用户消息重建本题上下文，换题清空历史。

九宫格题干包含九个候选姓名，提交其中一个完整姓名。九宫格在 preview 时随机揭开一个公共格，双方看到相同图片。该格不占选格或求助次数。获得作答权后须再选一格。

看图、诗经、数学和九宫格题首答方已求助时，裁判判错或系统判定超时后，补答方只继承提示，不加时、不消耗次数、不扣分。每次换队按本题基础时限重新计时，默认普通题 10 秒、代码题 30 秒。只有本队主动求助成功，才在当时的剩余时间上增加本局设置的求助时长（默认 10 秒）。例如剩 3 秒求助后还剩 13 秒。读取 hint 即可，数学题只交一个选项字母。九宫格保留已揭格，补答方仍可自行选格并另用一次求助多揭一格，此时按本队主动求助加时。其他题型没有可继承提示。 inherited 为继承方 A、B 或 null。新题会清空。

arc 题在 prompt 内发送 JSON 二维矩阵，image 始终为空。用 answer 提交 JSON 二维矩阵的字符串形式。

preview 到达后立刻发送 {"rev":当前版本号,"action":"received"}，不要等模型推理。buzz 通知不重复发送大图，使用 preview 缓存。sync_error 时等待裁判重新同步。

每次从最新快照取 rev，逐个发送动作。以下各行独立举例。

```json
{"rev":5,"action":"buzz"}
{"rev":6,"action":"help"}
{"rev":7,"action":"pick","value":5}
{"rev":8,"action":"ask","value":"是动物吗？"}
{"rev":9,"action":"answer","value":"猫"}
```

错误消息只有 error 字段。stale 表示动作已过期，禁止沿用旧版本重放。长图片建议将 WebSocket 消息上限设为 16 MB。参见[同步与公平性](06_同步发题与公平性.md)。

猜物题由 prompt 提供开局类别。events 按轮包含裁判确认的 ask 与 yes、no 或 inappropriate，或 answer 与 correct、wrong。inappropriate 表示问题不合适，不代表否定。裁判可纠正提交类型，使用判定后的历史。每轮交替后以新 remaining 为准。

猜物题提问、问题不合适、猜错和单轮超时均不扣分。每次转交都重新获得完整的普通答题时间。双方共用 20 轮，任一轮猜对得 25 分并结束本题。第 20 轮仍未猜中，双方各扣 5 分，只结算一次。

每局八类各两题，共 16 题。本题 result 后服务器自动发布下一题 preview 或 finished，超时自动转交或结算。无需发送推进指令。代码测试结果仅供裁判查看。跨机启动见[讲义](04_学生实验讲义.md)。

## 跨网段自动报到

示例客户端设置 --judge-ip 并监听开发机网卡后，自动向裁判网页端口（--judge-port 默认 8080）发送 POST /api/agent-presence?port=9001，带 X-LMFS-Agent 请求头，值为 1。自行实现客户端时，在开始监听后立即发送，再每 15 秒刷新。JSON 响应包含 address、ttl，验证有效期 60 秒。无需提交 IP。地址来自实际 TCP 连接。网页填写返回的 address，队伍协议和健康检查保持不变。显式限制地址时自动报到停用，按网页显示范围接入。

要求裁判机与开发机能双向连接。跨网段允许可路由的私有 IPv4。若经过 NAT、代理或防火墙，需要管理员保证裁判能直接回连开发机且开发机允许裁判的实际源地址。报到不能代替路由或转发。
