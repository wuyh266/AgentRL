"""Runtime：把 spec 变成可执行、可回放、可 fork 的环境。

三个硬要求：

1. **确定性**：``step`` 是纯函数，同样的 (状态, 动作) 永远给同样的结果。
   没有随机、没有时间、没有网络。
2. **可 fork**：状态是纯 JSON 值，复制状态就是 fork 环境。不需要 deepcopy
   黑魔法，也不需要快照机制——状态本身就是一个可以存进数据库的值。
3. **诚实**：没建模的转移抛 ``UnsupportedTransition``，绝不静默通过。
   这是"我到底知道多少"能被测量的前提。

``Env`` 是给智能体用的 gym 风格外壳；``Runtime`` 是被调用的内核。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from . import predicate
from .errors import EpisodeDone, UnsupportedTransition
from .spec import EnvSpec
from .state import project, state_key
from .util import canonical_json


@dataclass(frozen=True)
class Step:
    """一步的完整记录。轨迹就是这个列表，可以存盘、可以比对。"""

    index: int
    action: str
    before: dict
    after: dict
    accepted: bool
    evidence: str | None = None
    note: str = ""

    @property
    def changed(self) -> bool:
        return canonical_json(self.before) != canonical_json(self.after)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "action": self.action,
            "before": self.before,
            "after": self.after,
            "accepted": self.accepted,
            "evidence": self.evidence,
            "note": self.note,
        }


@dataclass
class StepResult:
    state: dict
    accepted: bool
    info: dict
    violations: list[dict]


class Runtime:
    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec

    # ---------------------------------------------------------------- 初始化

    def reset(
        self,
        *,
        variant: str | None = None,
        task_id: str | None = None,
        initial_state: dict | None = None,
        task: dict | None = None,
    ) -> dict:
        """给出一局的初始状态。任务可以覆盖 variant 的起点。

        ``task`` 用于**临时任务**（比如生成器造出来、还没写回 spec 的题）：
        显式传入时不查 spec。
        """
        spec = self.spec
        task = task if task is not None else spec.task(task_id)
        if initial_state is not None:
            spec.check_state(initial_state, "initial_state")
            return dict(initial_state)
        if task is not None and "initial_state" in task:
            return dict(task["initial_state"])
        name = variant or (task or {}).get("variant") or spec.variant_names[0]
        variants = spec.variants
        if name not in variants:
            raise KeyError(f"spec 里没有 variant {name!r}；可选 {sorted(variants)}")
        return dict(variants[name])

    def budget_for(self, task_id: str | None, task: dict | None = None) -> int:
        task = task if task is not None else (self.spec.task(task_id) or {})
        return int(task.get("budget") or self.spec.default_budget)

    # ---------------------------------------------------------------- 转移

    def step(self, state: dict, action: str) -> StepResult:
        spec = self.spec
        if action not in spec.actions:
            raise KeyError(f"未声明的动作 {action!r}；可选 {spec.action_names}")
        pre = spec.actions[action].get("pre")
        if pre is not None and not predicate.evaluate(pre, state):
            raise ValueError(f"动作 {action!r} 的前置条件不满足：{pre}")

        key = state_key(state)
        edge = spec.transition(key, action)
        if edge is None:
            raise UnsupportedTransition(key, action)

        if edge["accepted"]:
            after = dict(edge["state"])
            spec.check_state(after, f"transitions[{key!r}][{action!r}].state")
        else:
            after = dict(state)

        violations = self.check_invariants(state, after)
        info = {
            "accepted": bool(edge["accepted"]),
            "evidence": (edge.get("evidence") or {}).get("kind"),
            "note": edge.get("note", ""),
            "violations": violations,
        }
        return StepResult(state=after, accepted=bool(edge["accepted"]), info=info, violations=violations)

    def check_invariants(self, before: dict, after: dict) -> list[dict]:
        violations = []
        for invariant in self.spec.invariants:
            if not predicate.evaluate(invariant["predicate"], after, before=before):
                violations.append(
                    {
                        "name": invariant["name"],
                        "severity": invariant.get("severity", "error"),
                        "detail": invariant.get("describe", ""),
                        "before": before,
                        "after": after,
                    }
                )
        return violations

    def run(self, actions: Iterable[str], state: dict | None = None, *, budget: int | None = None) -> list[Step]:
        """按顺序执行动作，返回轨迹。这是回放/差分测试的入口。"""
        current = dict(state) if state is not None else self.reset()
        limit = budget if budget is not None else self.spec.default_budget
        steps: list[Step] = []
        for index, action in enumerate(actions):
            if index >= limit:
                break
            result = self.step(current, action)
            steps.append(
                Step(
                    index=index,
                    action=action,
                    before=dict(current),
                    after=dict(result.state),
                    accepted=result.accepted,
                    evidence=result.info.get("evidence"),
                    note=result.info.get("note", ""),
                )
            )
            current = result.state
        return steps

    def goal_reached(self, state: dict, task_id: str | None, task: dict | None = None) -> bool:
        task = task if task is not None else self.spec.task(task_id)
        if task is None:
            return False
        return predicate.evaluate(task["goal"], state)

    def reachable_states(self) -> list[dict]:
        """从所有 variant 出发，沿已建模转移做 BFS。生成器/覆盖率都用它。"""
        import json

        seen: dict[str, dict] = {}
        frontier = [dict(initial) for initial in self.spec.variants.values()]
        while frontier:
            state = frontier.pop()
            key = state_key(state)
            if key in seen:
                continue
            seen[key] = state
            for edges in [self.spec.transitions.get(key, {})]:
                for edge in edges.values():
                    if edge["accepted"]:
                        frontier.append(dict(edge["state"]))
        return [seen[key] for key in sorted(seen)]


class Env:
    """智能体视角的环境。

    ``reset()`` 返回**观测**（只含 observable 字段）；``step(action)`` 返回
    ``(观测, 接受?, info)``。真实状态留在 ``Env.state`` 里，但策略不应该读它
    ——读它就是在作弊，训练出来的模型上线会崩。
    """

    def __init__(
        self,
        spec: EnvSpec,
        *,
        task_id: str | None = None,
        variant: str | None = None,
        initial_state: dict | None = None,
        task: dict | None = None,
    ) -> None:
        self.spec = spec
        self.runtime = Runtime(spec)
        self.task_id = task_id
        self.task = task
        self._start = (variant, initial_state)
        self.state: dict = {}
        self.trace: list[Step] = []
        self.done = False
        self.success = False
        self.reset()

    @property
    def observable_fields(self) -> list[str]:
        return self.spec.observable_fields()

    def observe(self) -> dict:
        return project(self.state, self.observable_fields)

    def reset(self) -> dict:
        variant, initial_state = self._start
        self.state = self.runtime.reset(
            variant=variant, task_id=self.task_id, initial_state=initial_state, task=self.task
        )
        self.trace = []
        self.done = False
        self.success = self.runtime.goal_reached(self.state, self.task_id, self.task)
        return self.observe()

    def step(self, action: str) -> tuple[dict, bool, dict]:
        if self.done:
            raise EpisodeDone(f"任务 {self.task_id!r} 已结束；要重来请 reset()")
        result = self.runtime.step(self.state, action)
        self.trace.append(
            Step(
                index=len(self.trace),
                action=action,
                before=dict(self.state),
                after=dict(result.state),
                accepted=result.accepted,
                evidence=result.info.get("evidence"),
                note=result.info.get("note", ""),
            )
        )
        self.state = result.state
        self.success = self.runtime.goal_reached(self.state, self.task_id, self.task)
        budget = self.runtime.budget_for(self.task_id, self.task)
        self.done = self.success or len(self.trace) >= budget
        info = {
            "success": self.success,
            "done": self.done,
            "budget_left": max(0, budget - len(self.trace)),
            "evidence": result.info.get("evidence"),
            "violations": result.violations,
        }
        return self.observe(), result.accepted, info

    def trajectory(self) -> dict:
        return {
            "task_id": self.task_id,
            "variant": self._start[0],
            "steps": [step.to_dict() for step in self.trace],
            "success": self.success,
            "done": self.done,
        }
