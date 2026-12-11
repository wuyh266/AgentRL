"""策略：跑环境的人（或模型）。

框架只约定 ``choose(observation, info) -> action``。这样训练时接模型、
测试时接随机策略、复现时接脚本，都不用改环境。
"""

from __future__ import annotations

import random
from typing import Any, Protocol, Sequence, runtime_checkable

from .errors import AgentRLError


@runtime_checkable
class Policy(Protocol):
    def choose(self, observation: dict, info: dict) -> str: ...


class RandomPolicy:
    """可用动作里均匀随机。作为基线：任何学习方法的成功率必须显著高过它。"""

    def __init__(self, actions: Sequence[str], seed: int = 0) -> None:
        self.actions = list(actions)
        self.rng = random.Random(seed)

    def choose(self, observation: dict, info: dict) -> str:
        return self.rng.choice(self.actions)


class ScriptedPolicy:
    """按固定序列走。复现实验、写 holdout 用。走完就重复最后一个动作。"""

    def __init__(self, actions: Sequence[str]) -> None:
        if not actions:
            raise AgentRLError("ScriptedPolicy 需要至少一个动作")
        self.actions = list(actions)
        self.position = 0

    def choose(self, observation: dict, info: dict) -> str:
        action = self.actions[min(self.position, len(self.actions) - 1)]
        self.position += 1
        return action


class ModelPolicy:
    """接一个外部模型：任何有 ``propose_action(observation, actions)`` 的对象。

    这里刻意不做 tokenizer / prompt 模板——那些属于训练侧，不属于环境侧。
    """

    def __init__(self, model: Any, actions: Sequence[str]) -> None:
        self.model = model
        self.actions = list(actions)

    def choose(self, observation: dict, info: dict) -> str:
        action = self.model.propose_action(observation, self.actions)
        if action not in self.actions:
            raise AgentRLError(f"模型给出了非法动作 {action!r}")
        return action


def load_policy(spec_text: str | None, actions: Sequence[str], *, seed: int = 0) -> Policy:
    """从命令行字符串构造策略：``random`` / ``scripted:cancel,query`` / 模块路径。"""
    text = (spec_text or "random").strip()
    if text == "random":
        return RandomPolicy(actions, seed=seed)
    if text.startswith("scripted:"):
        return ScriptedPolicy([part for part in text.split(":", 1)[1].split(",") if part])
    raise AgentRLError(f"看不懂的策略 {text!r}；支持 random、scripted:a,b,c")
