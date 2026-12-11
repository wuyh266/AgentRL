"""状态：规范化、投影、哈希。

框架里所有"状态"都必须是纯 JSON 值（dict/list/str/num/bool/None）。
只有这样才能：算哈希、跨进程传、写进轨迹、被生成器改写。
"""

from __future__ import annotations

from typing import Any, Iterable

from .errors import SpecError
from .util import canonical_json, sha256_text

JSON_SCALARS = (str, int, float, bool, type(None))


def project(state: dict, fields: Iterable[str]) -> dict:
    """只保留指定字段，顺序按 fields 给定。

    这是"观测投影"：智能体看到的、以及做一致性比对时使用的视图。
    投影之外的字段（时间戳、内部 id）不参与比对——这是让 90% 一致率有意义的前提。
    """
    return {name: state.get(name) for name in fields}


def state_key(state: dict) -> str:
    """转移表的键。规范化 JSON，保证同一状态永远是同一个字符串。"""
    return canonical_json(state)


def state_hash(state: dict, length: int = 16) -> str:
    return sha256_text(state_key(state))[:length]


def assert_json_value(value: Any, where: str = "状态") -> None:
    """拒绝把自定义对象混进状态里——它会在序列化时才炸，那时已经离现场很远了。"""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SpecError(f"{where} 的键必须是字符串，收到 {key!r}")
            assert_json_value(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_json_value(item, f"{where}[{index}]")
        return
    if not isinstance(value, JSON_SCALARS):
        raise SpecError(f"{where} 含非 JSON 值：{type(value).__name__} {value!r}")
