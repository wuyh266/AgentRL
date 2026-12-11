"""Oracle：虚拟环境与真实环境的差分测试器。

这是整个课题的**测量仪器**，不是辅助工具。指标"关键状态转移及任务结果一致率
≥90%"就是从这里出来的，所以它必须：

- 只比 ``observable`` 字段（观测投影）。比不可观测量等于作弊，训练时模型看不见。
- 区分"状态不一致"和"接受性不一致"——前者说明模型错了，后者说明**动作契约**错了，
  两者要修的地方完全不同。
- 报告每条差异的上下文，而不是只给一个百分数。百分数不能拿来修 bug。

三个入口：

- ``compare_trajectories(reference, candidate)``  两条轨迹逐 step 比对
- ``replay_cassette(spec, path)``                 用录制数据当真实环境，测虚拟环境
- ``compare_transitions(observations)``           把零散观测汇总成一致率
"""

from __future__ import annotations

from typing import Iterable

from .driver import CassetteDriver
from .runtime import Runtime
from .spec import EnvSpec
from .state import project


def _project(state: dict | None, fields: list[str] | None) -> dict | None:
    if state is None:
        return None
    return project(state, fields) if fields is not None else dict(state)


def _diff_dicts(expected: dict, actual: dict) -> list[dict]:
    changes = []
    for key in sorted(set(expected) | set(actual)):
        if expected.get(key) != actual.get(key):
            changes.append({"field": key, "expected": expected.get(key), "actual": actual.get(key)})
    return changes


def compare_trajectories(
    reference: dict,
    candidate: dict,
    *,
    observable: Iterable[str] | None = None,
    label: str = "",
) -> dict:
    """逐 step 比对两条轨迹（reference = 真实，candidate = 虚拟）。

    ``observable`` 传入要比较的字段；传 None 表示比较全部字段。
    """
    fields = list(observable) if observable is not None else None
    ref_steps = reference.get("steps", [])
    cand_steps = candidate.get("steps", [])
    total = max(len(ref_steps), len(cand_steps))

    differences: list[dict] = []
    state_matches = 0
    accept_matches = 0
    transition_matches = 0
    by_action: dict[str, dict] = {}

    for index in range(total):
        ref = ref_steps[index] if index < len(ref_steps) else None
        cand = cand_steps[index] if index < len(cand_steps) else None
        action = (ref or cand or {}).get("action", "?")

        bucket = by_action.setdefault(action, {"steps": 0, "matches": 0})
        bucket["steps"] += 1

        if ref is None or cand is None:
            differences.append(
                {
                    "index": index,
                    "action": action,
                    "kind": "length_mismatch",
                    "detail": "只有真实侧" if cand is None else "只有虚拟侧",
                }
            )
            continue

        expected_before = _project(ref.get("before"), fields)
        actual_before = _project(cand.get("before"), fields)
        expected_after = _project(ref.get("after"), fields)
        actual_after = _project(cand.get("after"), fields)

        state_ok = expected_after == actual_after
        accept_ok = bool(ref.get("accepted")) == bool(cand.get("accepted"))
        if state_ok:
            state_matches += 1
        if accept_ok:
            accept_matches += 1
        if state_ok and accept_ok:
            transition_matches += 1
            bucket["matches"] += 1

        if not state_ok or not accept_ok:
            if expected_before != actual_before:
                # 上游已经错了，这一步的差异是连带的，单独标出来避免重复归因
                kind = "precondition_drift"
            elif not accept_ok and state_ok:
                kind = "accept_mismatch"
            else:
                kind = "state_mismatch"
            differences.append(
                {
                    "index": index,
                    "action": action,
                    "kind": kind,
                    "accept": {"expected": ref.get("accepted"), "actual": cand.get("accepted")},
                    "before_drift": _diff_dicts(expected_before, actual_before),
                    "state_diff": _diff_dicts(expected_after, actual_after),
                    "reference_after": expected_after,
                    "candidate_after": actual_after,
                }
            )

    def rate(hits: int) -> float:
        return round(hits / total, 4) if total else 0.0

    return {
        "label": label,
        "compared_steps": total,
        "state_agreement": rate(state_matches),
        "accept_agreement": rate(accept_matches),
        "transition_agreement": rate(transition_matches),
        "success_agreement": bool(reference.get("success")) == bool(candidate.get("success")),
        "reference_success": bool(reference.get("success")),
        "candidate_success": bool(candidate.get("success")),
        "by_action": {
            action: {
                "steps": stat["steps"],
                "matches": stat["matches"],
                "agreement": round(stat["matches"] / stat["steps"], 4),
            }
            for action, stat in sorted(by_action.items())
        },
        "differences": differences,
    }


def replay_cassette(spec: EnvSpec, path, *, strict: bool = True, label: str = "") -> dict:
    """把 cassette 当真值，让虚拟环境重跑一遍，返回一致率报告。

    每一步都从**上一次真实状态**继续（而不是虚拟状态），这样单步错误不会
    污染后面所有步骤的比对——我们要测的是"给定同一个输入，输出对不对"。
    """
    driver = CassetteDriver(path, strict=False)  # 由我们自己报告不匹配，不提前抛
    runtime = Runtime(spec)
    fields = spec.observable_fields()

    state = dict(driver.calls[0]["state_before"]) if driver.calls else {}
    steps = []
    for position, record in enumerate(driver.calls):
        action = record["action"]
        before = dict(record["state_before"])
        real_after = dict(record["response"].get("state", before))
        real_accept = bool(record["response"].get("accepted", record["response"].get("ok", False)))
        try:
            result = runtime.step(before, action)
            virtual_after = dict(result.state)
            virtual_accept = bool(result.accepted)
            error = None
        except Exception as exc:  # 未建模转移等
            virtual_after = dict(before)
            virtual_accept = False
            error = f"{type(exc).__name__}: {exc}"
        steps.append(
            {
                "index": position,
                "action": action,
                "before": before,
                "after": virtual_after,
                "accepted": virtual_accept,
                "reference_after": real_after,
                "reference_accepted": real_accept,
                "error": error,
                "strict_match": record.get("state_before") == before,
            }
        )
        state = real_after

    reference = {
        "steps": [
            {
                "index": step["index"],
                "action": step["action"],
                "before": step["before"],
                "after": step["reference_after"],
                "accepted": step["reference_accepted"],
            }
            for step in steps
        ],
        "success": False,
    }
    candidate = {
        "steps": [
            {
                "index": step["index"],
                "action": step["action"],
                "before": step["before"],
                "after": step["after"],
                "accepted": step["accepted"],
            }
            for step in steps
        ],
        "success": False,
    }
    report = compare_trajectories(reference, candidate, observable=fields, label=label or str(path))
    report["errors"] = [step for step in steps if step["error"]]
    report["cassette"] = str(path)
    report["cassette_calls"] = len(driver.calls)
    report["env_id"] = spec.env_id
    report["spec_digest"] = spec.digest()
    return report


def compare_transitions(observations: Iterable[dict], *, observable: Iterable[str] | None = None) -> dict:
    """把一堆单步观测（每条含 before/after/accepted）汇总成一致率。

    用于"不在 cassette 里的零散真实观测"：每次跑完一个环境，把结果追加进来，
    这条曲线就是论文里的保真度进展图。
    """
    fields = list(observable) if observable is not None else None
    observations = list(observations)
    differences = []
    matches = 0
    for entry in observations:
        expected = _project(entry.get("real_after"), fields)
        actual = _project(entry.get("virtual_after"), fields)
        accept_ok = bool(entry.get("real_accepted")) == bool(entry.get("virtual_accepted"))
        state_ok = expected == actual
        if state_ok and accept_ok:
            matches += 1
        else:
            differences.append(
                {
                    "action": entry.get("action"),
                    "kind": "accept_mismatch" if state_ok else "state_mismatch",
                    "expected": expected,
                    "actual": actual,
                    "state_diff": _diff_dicts(expected, actual),
                }
            )
    total = len(observations)
    return {
        "compared_steps": total,
        "transition_agreement": round(matches / total, 4) if total else 0.0,
        "matches": matches,
        "differences": differences,
    }


def merge_reports(reports: Iterable[dict]) -> dict:
    """多个环境的报告合成一个总报告（论文里那张表）。"""
    reports = list(reports)
    if not reports:
        return {"environments": 0}
    total = sum(report["compared_steps"] for report in reports)
    matched = sum(
        round(report["transition_agreement"] * report["compared_steps"]) for report in reports
    )
    return {
        "environments": len(reports),
        "compared_steps": total,
        "transition_agreement": round(matched / total, 4) if total else 0.0,
        "per_environment": [
            {
                "env_id": report.get("env_id", ""),
                "cassette": report.get("cassette", ""),
                "steps": report["compared_steps"],
                "agreement": report["transition_agreement"],
            }
            for report in reports
        ],
    }
