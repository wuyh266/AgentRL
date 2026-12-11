"""异常分层。

框架里最重要的区分不是"出错了"，而是**谁的知识不够**：

- ``SpecError``              —— 环境模型写错了（作者的问题，要修）
- ``UnsupportedTransition``  —— 虚拟环境没建模这条转移（知识的缺口，要补数据）
- ``InvariantViolation``     —— 模型自相矛盾（发现了真 bug 或错的断言）
- ``CassetteMiss``           —— 回放和录制对不上（录制不完整或环境漂移）
- ``DriverError``            —— 真实系统不可用（外部问题，可重试）

上层据此决定"报错退出"还是"记录下来继续探索"，不要把五种事情混成一个 Exception。
"""

from __future__ import annotations


class AgentRLError(Exception):
    """所有框架异常的基类。"""


class SpecError(AgentRLError):
    """spec 不合法：字段缺失、类型不符、转移引用了未声明的动作等。"""


class UnsupportedTransition(AgentRLError):
    """虚拟环境没有这条 (状态, 动作) 转移。

    这是**知识缺口**，不是崩溃：说明探索还没有覆盖到，应当被记入覆盖率报告，
    而不是悄悄返回一个默认结果。
    """

    def __init__(self, state_key: str, action: str) -> None:
        self.state_key = state_key
        self.action = action
        super().__init__(f"未建模的转移 action={action!r} state={state_key}")


class InvariantViolation(AgentRLError):
    """一条不变量在转移后被打破。"""

    def __init__(self, name: str, detail: str, before: dict, after: dict) -> None:
        self.name = name
        self.before = before
        self.after = after
        super().__init__(f"不变量 {name!r} 被打破：{detail} | before={before} after={after}")


class DriverError(AgentRLError):
    """真实系统（或录制）层面失败。"""


class CassetteMiss(AgentRLError):
    """回放请求和录制内容对不上：序列不同、动作不同，或录制不完整。"""


class EpisodeDone(AgentRLError):
    """在一局已经结束的环境上继续 step。"""
