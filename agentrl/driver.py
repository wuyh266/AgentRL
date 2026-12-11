"""驱动层：把"虚拟环境"和"真实环境"接在同一个接口上。

所有真实世界的脏东西（HTTP、登录、超时、重试、字段翻译）都关在 driver 里。
runtime 完全不知道外面有没有网络。

三个实现：

- ``Driver``           接口（协议）
- ``RecordDriver``     包住任意 driver，把每次调用写成 JSONL
- ``CassetteDriver``   从 JSONL 回放，**严格模式下对不上就抛 CassetteMiss**

为什么 cassette 要严格：它是这次实验的**真值**。一个宽松的 mock 会让差分测试
变成"虚拟环境和自己比较"，一致率 100% 但没有任何意义。宁可红，不要假绿。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .errors import CassetteMiss
from .util import append_jsonl, read_jsonl, sha256_text

CASSETTE_VERSION = 1


@runtime_checkable
class Driver(Protocol):
    """真实环境的最小接口。

    ``reset(initial_state)`` 把外部系统带到指定状态（或尽量接近），
    ``act(action, params)`` 执行一次动作并返回结果。
    返回值必须包含 ``"state"``（按 spec 的 state_schema 投影后的 dict）。
    """

    def reset(self, initial_state: dict) -> dict: ...

    def act(self, action: str, params: dict | None = None) -> dict: ...

    def close(self) -> None: ...


def _response_payload(response: dict) -> dict:
    payload = dict(response)
    payload.pop("state_before", None)
    return payload


class RecordDriver:
    """录制器：真实 driver 的透明包装。

    录下来的东西要能**单独**支撑一次回放——所以每条记录都带 ``state_before``。
    这样回放时能验证"我以为是这个状态，实际是不是"，而不是只看动作名对不对。
    """

    def __init__(self, backend: Driver, path: str | Path, *, env_id: str = "", spec_digest: str = "") -> None:
        self.backend = backend
        self.path = Path(path)
        self.seq = 0
        if not self.path.exists():
            append_jsonl(
                self.path,
                {
                    "kind": "header",
                    "version": CASSETTE_VERSION,
                    "env_id": env_id,
                    "spec_digest": spec_digest,
                    "backend": type(backend).__name__,
                },
            )
        self._current: dict = {}

    def reset(self, initial_state: dict) -> dict:
        state = self.backend.reset(initial_state)
        self._current = dict(state)
        return state

    def act(self, action: str, params: dict | None = None) -> dict:
        response = self.backend.act(action, params)
        record = {
            "kind": "call",
            "seq": self.seq,
            "action": action,
            "params": params or {},
            "state_before": dict(self._current),
            "response": _response_payload(response),
        }
        append_jsonl(self.path, record)
        self.seq += 1
        self._current = dict(response.get("state") or self._current)
        return response

    def close(self) -> None:
        self.backend.close()


class CassetteDriver:
    """回放器。

    用法::

        driver = CassetteDriver("adapters/medusa_order/cassette_observed.jsonl")
        driver.reset({"status": "pending", ...})   # 期望的起点
        driver.act("cancel")                       # 必须与下一条记录匹配
    """

    def __init__(self, path: str | Path, *, strict: bool = True) -> None:
        self.path = Path(path)
        self.strict = strict
        rows = read_jsonl(self.path)
        if not rows:
            raise CassetteMiss(f"cassette 是空的：{self.path}")
        header = rows[0]
        self.header = header if header.get("kind") == "header" else {}
        self.calls = [row for row in rows if row.get("kind", "call") == "call"]
        self.position = 0
        self.mismatches: list[dict] = []

    def __len__(self) -> int:
        return len(self.calls)

    @property
    def exhausted(self) -> bool:
        return self.position >= len(self.calls)

    def reset(self, initial_state: dict) -> dict:
        self.position = 0
        if self.strict and self.calls:
            expected = self.calls[0].get("state_before")
            if expected is not None and expected != initial_state:
                raise CassetteMiss(
                    "cassette 的起点与你要求的不一致"
                    f"\n  期望: {json.dumps(expected, ensure_ascii=False, sort_keys=True)}"
                    f"\n  实际: {json.dumps(initial_state, ensure_ascii=False, sort_keys=True)}"
                )
        return dict(initial_state)

    def act(self, action: str, params: dict | None = None) -> dict:
        if self.exhausted:
            raise CassetteMiss(f"cassette 已播完，但环境还要执行 {action!r}（共 {len(self.calls)} 条）")
        record = self.calls[self.position]
        if record["action"] != action:
            detail = {
                "position": self.position,
                "expected_action": record["action"],
                "actual_action": action,
                "line": record,
            }
            if self.strict:
                raise CassetteMiss(
                    f"回放第 {self.position} 条动作不匹配：期望 {record['action']!r}，实际 {action!r}"
                )
            self.mismatches.append(detail)
        self.position += 1
        response = dict(record["response"])
        response.setdefault("evidence", "observed")
        return response

    def close(self) -> None:
        return None

    def matches_action_sequence(self, actions: list[str]) -> bool:
        return [record["action"] for record in self.calls] == list(actions)


def load_cassette(path: str | Path, *, strict: bool = True) -> CassetteDriver:
    return CassetteDriver(path, strict=strict)


def cassette_digest(path: str | Path) -> str:
    return sha256_text(Path(path).read_bytes().decode("utf-8", "replace"))[:12]
