# W25 · V8 延迟与空提交审计 · 2026-12-25 CST
仅远程只读核查指定 Dev 摘要与错行。未改 V5–V7，未部署或干预 6102。
## L40 subset2a（总体 final P95 6495 ms）
- math 18→25/56，救回 9、误改 2。31 条错行均未收齐四路，22 条存在 missing，27 条存在 length（可重叠）。
- bank-45-09、47-09 的快答正确，四路只收一条，single_calc:accept_verified_calc 覆盖快答。结束尚余约 3.3 s。
- arc 8→24/56，无正确快答回退。32 条错行中 28 条 no_proposal，4 条选错。4 s 内部窗口内程序分支取消 62 次，D4 尝试 173、完成 60。
- code 47→47/56，9 条错行均有 missing。4.5 s 生成与矩阵共用预算，慢分支可耗尽验证时间。
- bank-26-11 两机均在 384 tokens 截断，函数可解析但 fallthrough，验证无替代，grading_text 将 invalid 过滤为空。
- L40 该题九路仅返回三路，其中一路截于 192 tokens，结束余 19.4 s。H800 余 22.3 s。均非整题超时。
- 缺少配对 5090 行及排队分段计时，无法逐题归因 −11/−5/−2 或区分排队和解码耗时。
## 本地修复与验证
- sprint_eval / solvers 保留通过 AST 和安全检查的弱代码作为保底，不提升验证等级。两机原文以首行签名回放均提交 902 字符。
- math 缺路时阻止未经佐证的单路改答，按两轮生成估时，上限 6.5 s。ARC 慢时默认窗口至 6.8 s，D4 降并发。
- CodeT 慢或快答无效时至 10 s，预留最多 1.5 s 做矩阵。快答服从会话安全期限，排队不再直接砍至 192。
- FLEX_BUDGET 压力下批并发最多 2，共享 vLLM 为首答留槽，先启动首批。跳过不足 24 tokens 的长验算。
- Python 3.13 tests/run_w2.py 全套 245 passed / 0 failed，52.70 s，见 status/w25_313.log。另限 asyncio 调试栈深度为 1 的独立复跑亦 245 通过（54.95 s）。
- 通过时禁用 pytest 插件自动加载、sys.tracebacklimit=5。此前 80 ms 模拟并发测试曾超时，未放宽断言。
- 无 GPU 复评。未证实恢复 36/29/49 或全局零空答。无可提交代码或安全检查失败仍可为空。
## 夜间任务与 SSH
- 22:00 PID 43320 曾运行，现已退出。ledger 22:00:20–22:09:49 共 300 条，matched 192、rejected 101、invalid 7，ecnu_candidates.jsonl 累计 197 行。
- 22:05 PID 90784 于 22:20:18 仍在运行，w18_night 的 code 0、math 0、picture 0、riddle 229 行。两任务错误日志均 0 字节。
- 37563 单次 SSH 成功，ai / gjzwzh，GPU 0、1 均为 NVIDIA A800 80GB PCIe，各 0/81920 MiB。
