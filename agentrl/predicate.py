"""谓词 DSL。

环境模型里的每一个条件（动作前置条件、任务目标、不变量）都是**可序列化数据**，
不是 Python 代码。三个理由：

1. spec 要能存成 JSON、能被生成器改写、能跨进程传；
2. 评审要看懂"你的目标是怎么定义的"，不该去读 lambda；
3. 禁止 ``eval()``，脏 spec 不会变成远程代码执行。

支持的形式（dict）::

    {"all": [p, ...]}                       全部成立
    {"any": [p, ...]}                       任一成立
    {"not": p}                              取反
    {"const": true}
    {"implies": [p, q]}                     p 成立则 q 必须成立
    {"changed": "field[.sub]"}              与上一步之前的状态不同（需 before）
    {"monotonic": "field", "direction": "non_decreasing"}   不变量专用（需 before）

    {"field": "status", "op": "eq", "value": "canceled"}
    op ∈ eq | ne | in | not_in | gt | gte | lt | lte | exists | is_null
"""

from __future__ import annotations

from typing import Any

from .errors import SpecError

LEAF_OPS = frozenset(
    {"eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "exists", "is_null"}
)
CONTAINER_KEYS = frozenset({"all", "any", "not", "const", "implies", "changed", "monotonic"})

_MISSING = object()
_ABSENT = object()


def get_field(state: dict, path: str, default: Any = _ABSENT) -> Any:
    """按 ``a.b.c`` 取字段；缺失时返回 default 或抛 KeyError。

    注意 default 的哨兵必须是独立的 ``_ABSENT``：调用方会用 ``_MISSING``
    当 default 来区分"没有这个字段"，两者不能是同一个对象。
    """
    cursor: Any = state
    for part in path.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            if default is not _ABSENT:
                return default
            raise KeyError(path)
        cursor = cursor[part]
    return cursor


def evaluate(pred: Any, state: dict, before: dict | None = None) -> bool:
    """在 state 上求值；``before`` 仅对 changed / monotonic 必需。"""
    if pred is None or pred is True:
        return True
    if pred is False:
        return False
    if not isinstance(pred, dict):
        raise SpecError(f"谓词必须是 dict 或 bool，收到 {type(pred).__name__}: {pred!r}")

    if "all" in pred:
        return all(evaluate(item, state, before) for item in _as_list(pred["all"], "all"))
    if "any" in pred:
        return any(evaluate(item, state, before) for item in _as_list(pred["any"], "any"))
    if "not" in pred:
        return not evaluate(pred["not"], state, before)
    if "const" in pred:
        return bool(pred["const"])
    if "implies" in pred:
        pair = pred["implies"]
        if not isinstance(pair, list) or len(pair) != 2:
            raise SpecError(f"implies 需要 [前件, 后件]，收到 {pair!r}")
        return (not evaluate(pair[0], state, before)) or evaluate(pair[1], state, before)
    if "changed" in pred:
        if before is None:
            raise SpecError("changed 需要 before 状态")
        field = pred["changed"]
        return get_field(state, field, _MISSING) != get_field(before, field, _MISSING)
    if "monotonic" in pred:
        return _evaluate_monotonic(pred, state, before)
    return _evaluate_leaf(pred, state)


def _as_list(value: Any, key: str) -> list:
    if not isinstance(value, list):
        raise SpecError(f"{key} 需要列表，收到 {value!r}")
    return value


def _evaluate_monotonic(pred: dict, state: dict, before: dict | None) -> bool:
    if before is None:
        raise SpecError("monotonic 需要 before 状态")
    field = pred.get("monotonic")
    direction = pred.get("direction", "non_decreasing")
    if not isinstance(field, str):
        raise SpecError(f"monotonic 需要字段名，收到 {field!r}")
    new = get_field(state, field, _MISSING)
    old = get_field(before, field, _MISSING)
    if new is _MISSING or old is _MISSING:
        return True  # 字段不存在时不判定，交给 schema 校验
    if direction == "non_decreasing":
        return new >= old
    if direction == "non_increasing":
        return new <= old
    raise SpecError(f"未知 direction {direction!r}")


def _evaluate_leaf(pred: dict, state: dict) -> bool:
    field = pred.get("field")
    op = pred.get("op", "eq")
    if not isinstance(field, str):
        raise SpecError(f"叶子谓词需要字符串 field，收到 {pred!r}")
    if op not in LEAF_OPS:
        raise SpecError(f"未知操作符 {op!r}")

    actual = get_field(state, field, _MISSING)
    if op == "exists":
        return actual is not _MISSING and actual is not None
    if op == "is_null":
        return actual is _MISSING or actual is None
    if actual is _MISSING:
        return False  # 字段缺失时任何比较都不成立（宁可判失败，不要静默成功）

    expected = pred.get("value")
    if op == "eq":
        return actual == expected
    if op == "ne":
        return actual != expected
    if op == "in":
        return actual in _as_list(expected, "value")
    if op == "not_in":
        return actual not in _as_list(expected, "value")
    try:
        if op == "gt":
            return actual > expected
        if op == "gte":
            return actual >= expected
        if op == "lt":
            return actual < expected
        if op == "lte":
            return actual <= expected
    except TypeError as error:
        raise SpecError(f"字段 {field!r} 与 {expected!r} 不可比较：{error}") from error
    raise SpecError(f"未实现的操作符 {op!r}")


def validate(pred: Any, where: str = "谓词") -> None:
    """结构校验：不需要真实状态就能查出错。"""
    if pred is None or isinstance(pred, bool):
        return
    if not isinstance(pred, dict):
        raise SpecError(f"{where} 必须是 dict 或 bool，收到 {type(pred).__name__}")
    keys = set(pred)
    if "all" in keys:
        for index, item in enumerate(_as_list(pred["all"], "all")):
            validate(item, f"{where}.all[{index}]")
        return
    if "any" in keys:
        for index, item in enumerate(_as_list(pred["any"], "any")):
            validate(item, f"{where}.any[{index}]")
        return
    if "not" in keys:
        validate(pred["not"], f"{where}.not")
        return
    if "const" in keys:
        return
    if "implies" in keys:
        pair = pred["implies"]
        if not isinstance(pair, list) or len(pair) != 2:
            raise SpecError(f"{where}.implies 需要 [前件, 后件]")
        validate(pair[0], f"{where}.implies[0]")
        validate(pair[1], f"{where}.implies[1]")
        return
    if "changed" in keys:
        if not isinstance(pred["changed"], str):
            raise SpecError(f"{where}.changed 需要字段名")
        return
    if "monotonic" in keys:
        if not isinstance(pred.get("monotonic"), str):
            raise SpecError(f"{where}.monotonic 需要字段名")
        if pred.get("direction", "non_decreasing") not in {"non_decreasing", "non_increasing"}:
            raise SpecError(f"{where}.monotonic.direction 非法")
        return
    if "field" not in keys:
        raise SpecError(f"{where} 缺少 field，也不是任何已知容器形式：{sorted(keys)}")
    if not isinstance(pred["field"], str):
        raise SpecError(f"{where}.field 必须是字符串")
    if pred.get("op", "eq") not in LEAF_OPS:
        raise SpecError(f"{where}.op 非法：{pred.get('op')!r}")
    if pred.get("op", "eq") in {"in", "not_in"} and not isinstance(pred.get("value"), list):
        raise SpecError(f"{where}.value 必须是列表")
