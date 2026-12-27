"""学生开发入口。只需修改本文件，启动命令仍为 python -m examples.pk_agent。

平台自动处理回执、状态版本、时限、动作发送和跨网段报到。请保留类名和接口签名。
每条连接创建一个实例。state 为当前公开快照，按只读使用，无需自行拼接历史。
常用字段如下。
  kind / number / turn    题型、题号、题内轮次
  prompt / image / hint   原题、当前可见图片 data URL 或空串、最新提示或 None
  events                  本题累计公开动作与裁判反馈，已经按顺序排列
  team / active           本队 A 或 B、当前作答方
  score / used            按 A、B 索引的比分、累计求助次数
  remaining               本阶段快照发出时剩余秒数，多个调用共用预算
  tiles / picked          已揭格编号、已选格的队别
随时可能因新状态或超时取消回调。使用 await，避免 time.sleep、阻塞式 HTTP 和后台遗留任务。
"""
import re
from .model_client import ModelClient


def object_action(text: str) -> tuple[str, str]:
    """把模型返回的 ASK / ANSWER 文本转换为猜物动作与正文。"""
    text=text.strip()
    prefix=re.match(r"^(ask|提问|answer|guess|猜测|答案)(?:\s*[:：]\s*|\s+)(.+)$",text,re.I|re.S)
    if prefix:
        return ("ask" if prefix[1].lower() in ("ask","提问") else "answer",prefix[2].strip())
    return ("ask" if text.endswith(("?","？")) else "answer",text)


class StudentAgent:
    def __init__(self, model: ModelClient, *, help_if_free: bool = False):
        """平台注入模型客户端与命令行选项。把自建框架的轻量初始化放在这里。"""
        self.model = model
        self.help_if_free = help_if_free
        self.memory = {}

    async def reset(self) -> None:
        """无参数，无返回值。平台在本连接首次收到某题时调用，清空上一题缓存。
        同题求助、补答、重新同步或猜物换轮不会触发。断线重连会创建新实例。
        如需整局记忆，另设属性，并考虑重连时如何从快照恢复。
        """
        self.memory.clear()

    async def on_preview(self, state: dict) -> None:
        """每次有效读题回执后调用。输入读题快照，返回 None，不直接抢答。
        可在此异步分析题目并将完成的结果写进 self.memory。进入抢答阶段时
        未完成的预推理会被取消。默认仅记录题型，不额外调用模型。
        例如只对 arc 预推理，可写 self.memory["draft"] = await self.model.infer(state)。
        """
        self.memory["kind"] = state["kind"]

    async def should_buzz(self, state: dict) -> bool:
        """输入抢答快照。True 表示立即抢答，False 表示本次不抢，仍可能补答。
        可综合 self.memory、state["score"] 和 state["team"] 决策。
        启动时指定 --wait 将跳过此接口。
        """
        return True

    async def should_help(self, state: dict) -> bool:
        """输入本队可求助的作答快照。True 申请求助，False 直接作答。
        返回 True 后平台等待更新，下一次作答使用新 hint / image 和剩余时间。
        已主动求助或只能继承提示时平台跳过本接口。九宫格补答仍可额外求助。
        示例仅在传入 --help-if-free 且还有免费次数时使用有提示的题型。
        自定义策略可直接返回布尔值，超出两次免费额度会扣分。
        """
        return (self.help_if_free and state["used"][state["team"]] < 2
                and state["kind"] in ("picture", "poem", "math", "cast"))

    async def choose_tile(self, state: dict) -> int:
        """仅九宫格获得作答权且尚未选格时调用，先选格再判断是否求助。
        输入含已揭开的 state["tiles"] 和当前图片。返回未揭开的 1–9 整数。
        按从左到右、从上到下编号。平台提交后等待新图，无需自己改图。
        """
        return next(i for i in (5, 1, 9, 3, 7, 2, 4, 6, 8) if i not in state["tiles"])

    async def answer(self, state: dict) -> str:
        """除猜物外的最终作答入口。输入含本题累计历史、当前图片和提示。
        返回 1–32000 字符的非空字符串。arc 返回二维数组的 JSON 字符串，
        数学求助后只交一个选项字母，代码题交完整源码，角色题交候选姓名。
        可将函数体替换为 return await self.framework.run(state)。
        自定义图文请求示例（请同时考虑 hint、events 和不同题型的输出格式）：
            return await self.model.generate(state["prompt"], image=state["image"])
        若缓存预判答案，先检查题面、提示、图片和公开历史是否改变。
        """
        return await self.model.infer(state)

    async def ask_or_guess(self, state: dict) -> tuple[str, str]:
        """仅猜物题调用。输入含 turn（双方共用，最多 20 轮）及完整 events。
        返回二元组 ("ask", "它是植物吗？") 或 ("answer", "苹果")。
        第二项为非空字符串，最长 32000 字符。第 20 轮建议直接猜测。
        默认让模型输出 ASK 或 ANSWER 前缀，再由本文件的 object_action 解析。
        """
        return object_action(await self.model.infer(state))
