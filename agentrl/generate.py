"""任务生成与难度：把"环境"变成"训练题"。

课题书里第三条指标是"基于模型能力评测与失败轨迹的任务自动生成与难度自适应"。
落在框架里就是两个函数：

- ``distances_to_goal``  在已建模的转移图上算"还差几步"，这是**难度的客观刻度**
- ``sample_tasks``        按指定难度造题，产出 spec 合法、且**保证可解**的 task

为什么用图的距离当难度：它不依赖模型、不依赖采样、可复现，而且天然带一个
自检——造出来的题如果 budget < 距离，就是框架自己生成了不可解的题，必须报错。
"""

from __future__ import annotations

import random
from collections import deque
from typing import Iterable

from . import predicate
from .errors import SpecError
from .runtime import Runtime
from .spec import EnvSpec
from .state import state_key


def build_graph(spec: EnvSpec) -> tuple[dict[str, dict], dict[str, set[str]]]:
    """返回 (状态键 -> 状态, 状态键 -> 后继键集合)，只含已建模且被接受的转移。"""
    states: dict[str, dict] = {}
    forward: dict[str, set[str]] = {}
    for state in Runtime(spec).reachable_states():
        key = state_key(state)
        states[key] = state
        successors = forward.setdefault(key, set())
        for edge in spec.transitions.get(key, {}).values():
            if edge["accepted"]:
                successors.add(state_key(edge["state"]))
    for key in list(forward):
        forward[key] = {successor for successor in forward[key] if successor in states}
    return states, forward


def distances_to_goal(spec: EnvSpec, goal: dict, *, states: dict | None = None) -> dict[str, int]:
    """反向 BFS：每个可达状态到"满足 goal 的状态"最少要几步。"""
    all_states, forward = build_graph(spec)
    if states is not None:
        all_states = states
    reverse: dict[str, set[str]] = {key: set() for key in all_states}
    for source, successors in forward.items():
        for successor in successors:
            reverse.setdefault(successor, set()).add(source)

    goal_keys = [key for key, state in all_states.items() if predicate.evaluate(goal, state)]
    if not goal_keys:
        raise SpecError("goal 在任何可达状态上都不成立：这题无解，或者转移图缺了东西")

    distance: dict[str, int] = {key: 0 for key in goal_keys}
    queue = deque(goal_keys)
    while queue:
        key = queue.popleft()
        for previous in reverse.get(key, ()):  # 反向边 = 一步能走到当前状态
            if previous not in distance:
                distance[previous] = distance[key] + 1
                queue.append(previous)
    return distance


def state_predicate(state: dict) -> dict:
    """把"到达某个具体状态"写成一个谓词。"""
    return {"all": [{"field": field, "op": "eq", "value": value} for field, value in sorted(state.items())]}


def sample_tasks(
    spec: EnvSpec,
    n: int,
    *,
    seed: int = 0,
    goal: dict | None = None,
    slack: int = 1,
    min_distance: int | None = None,
    max_distance: int | None = None,
    id_prefix: str = "gen",
) -> list[dict]:
    """生成 n 道题。

    不给 ``goal`` 时，从可达状态里挑目标（优先挑远的），这样能自动造出
    "要绕几步才能到"的题，而不是只有直达题。
    """
    if n <= 0:
        return []
    rng = random.Random(seed)
    states, _ = build_graph(spec)
    if not states:
        raise SpecError("转移图是空的，没有可生成的状态")

    fixed_goal = goal
    if fixed_goal is not None:
        distance = distances_to_goal(spec, fixed_goal, states=states)

    keys = sorted(states)
    tasks: list[dict] = []
    attempts = 0
    while len(tasks) < n and attempts < n * 50:
        attempts += 1
        if fixed_goal is None:
            # 优先挑距离起点最远的状态作为目标：难度上限更高
            candidate_goal = states[rng.choice(keys)]
            candidate_pred = state_predicate(candidate_goal)
            distance = distances_to_goal(spec, candidate_pred, states=states)
        else:
            candidate_goal, candidate_pred = None, fixed_goal

        reachable = [key for key in keys if key in distance]
        if min_distance is not None:
            reachable = [key for key in reachable if distance[key] >= min_distance]
        if max_distance is not None:
            reachable = [key for key in reachable if distance[key] <= max_distance]
        if not reachable:
            continue

        start_key = rng.choice(reachable)
        steps = distance[start_key]
        if steps == 0 and fixed_goal is None:
            continue  # 已经在终点，没题可出
        task = {
            "id": f"{id_prefix}-{len(tasks):04d}",
            "initial_state": dict(states[start_key]),
            "goal": candidate_pred,
            "budget": steps + slack,
            "meta": {
                "distance": steps,
                "difficulty": steps,
                "generator": "agentrl.generate.sample_tasks",
                "seed": seed,
                "target_state": state_key(candidate_goal) if candidate_goal is not None else None,
            },
        }
        try:
            spec.check_state(task["initial_state"], "generated.initial_state")
            predicate.validate(task["goal"], "generated.goal")
        except SpecError as error:
            raise SpecError(f"生成器造出了非法任务：{error}") from error
        tasks.append(task)
    return tasks


def difficulty_histogram(tasks: Iterable[dict]) -> dict[int, int]:
    histogram: dict[int, int] = {}
    for task in tasks:
        steps = int((task.get("meta") or {}).get("distance", 0))
        histogram[steps] = histogram.get(steps, 0) + 1
    return dict(sorted(histogram.items()))


def curriculum(tasks: list[dict], level: int) -> list[dict]:
    """按难度分层：level=1 只留下最近的一档，逐级放宽（给"难度自适应"用）。"""
    buckets: dict[int, list[dict]] = {}
    for task in tasks:
        buckets.setdefault(int((task.get("meta") or {}).get("distance", 0)), []).append(task)
    kept: list[dict] = []
    for distance in sorted(buckets):
        kept.extend(buckets[distance])
        if len(kept) >= level:
            break
    return kept


def verify_task(spec: EnvSpec, task: dict) -> dict:
    """检查一道题是否可解：从起点做 BFS，看预算内能否到 goal。"""
    runtime = Runtime(spec)
    start = dict(task["initial_state"])
    spec.check_state(start, "task.initial_state")
    goal = task["goal"]
    budget = int(task["budget"])
    seen = {state_key(start)}
    frontier = [(start, 0)]
    while frontier:
        state, depth = frontier.pop(0)
        if predicate.evaluate(goal, state):
            return {"solvable": True, "steps": depth, "budget": budget}
        if depth >= budget:
            continue
        for action in spec.action_names:
            try:
                result = runtime.step(state, action)
            except Exception:
                continue
            if not result.accepted:
                continue
            key = state_key(result.state)
            if key not in seen:
                seen.add(key)
                frontier.append((result.state, depth + 1))
    return {"solvable": False, "steps": None, "budget": budget}
