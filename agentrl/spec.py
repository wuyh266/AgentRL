"""EnvSpec：环境模型。

一句话：**一份 spec 就是一个可执行环境**。它同时是数据（能存、能生成、能比对）
和合同（声明了哪些字段、哪些动作、哪些转移有证据）。

spec 的结构（version 0.1）::

    spec_version   字符串，目前 "0.1"
    env_id         环境标识，如 "medusa-order/cancel"
    domain         领域标签，用于给同类环境分组
    description    人读的说明
    default_budget 一局的默认步数上限
    state_schema   {字段名: {type, values?, min?, max?, observable?, describe?}}
    actions        {动作名: {description?, pre?, params?}}
    variants       [{name, weight, initial}]           环境的起点集合
    tasks          [{id, variant?, initial_state?, goal, budget?, allowed_actions?}]
    invariants     [{name, predicate, severity?}]
    transitions    {状态键: {动作名: {accepted, state?, evidence?, note?}}}
    provenance     {source, observed_at?, evidence_files?, builder?}

``transitions`` 是这张 spec 的"物理定律"：状态键由 ``state.state_key`` 规范化得到，
值给出该动作在该状态下的结果。**没有列出的 (状态, 动作) 是"未建模"，不是"什么都不发生"**
——运行时会把它们变成 ``UnsupportedTransition``，并计入覆盖率报告。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import predicate
from .errors import SpecError
from .state import assert_json_value, state_key
from .util import canonical_json, load_json, sha256_text

SPEC_VERSION = "0.1"
FIELD_TYPES = frozenset({"enum", "int", "float", "str", "bool"})
EVIDENCE_KINDS = frozenset({"observed", "inferred", "generated"})


@dataclass(frozen=True)
class FieldSpec:
    name: str
    type: str
    values: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    observable: bool = True
    describe: str = ""


class EnvSpec:
    """不可变的环境模型。所有校验在构造时一次做完。"""

    def __init__(self, raw: dict, *, source: str | Path | None = None) -> None:
        if not isinstance(raw, dict):
            raise SpecError("spec 顶层必须是 dict")
        self.raw = raw
        self.source = str(source) if source is not None else None
        self._validate()

    # ---------------------------------------------------------------- 装载

    @classmethod
    def from_path(cls, path: str | Path) -> "EnvSpec":
        return cls(load_json(path), source=path)

    @classmethod
    def from_dict(cls, raw: dict) -> "EnvSpec":
        return cls(raw)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.raw))  # 深拷贝，防止外部改到 internals

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return path

    def digest(self, length: int = 12) -> str:
        return sha256_text(canonical_json(self.raw))[:length]

    # ---------------------------------------------------------------- 访问器

    @property
    def spec_version(self) -> str:
        return self.raw["spec_version"]

    @property
    def env_id(self) -> str:
        return self.raw["env_id"]

    @property
    def domain(self) -> str:
        return self.raw.get("domain", "")

    @property
    def description(self) -> str:
        return self.raw.get("description", "")

    @property
    def default_budget(self) -> int:
        return int(self.raw.get("default_budget", 8))

    @property
    def state_schema(self) -> dict[str, FieldSpec]:
        return self._fields

    @property
    def actions(self) -> dict[str, dict]:
        return self.raw["actions"]

    @property
    def action_names(self) -> list[str]:
        return list(self.raw["actions"])

    @property
    def transitions(self) -> dict[str, dict[str, dict]]:
        return self.raw["transitions"]

    @property
    def invariants(self) -> list[dict]:
        return self.raw.get("invariants", [])

    @property
    def tasks(self) -> list[dict]:
        return self.raw.get("tasks", [])

    @property
    def provenance(self) -> dict:
        return self.raw.get("provenance", {})

    @property
    def variants(self) -> dict[str, dict]:
        return {variant["name"]: variant["initial"] for variant in self.raw["variants"]}

    @property
    def variant_names(self) -> list[str]:
        return [variant["name"] for variant in self.raw["variants"]]

    def variant_weights(self) -> list[float]:
        return [float(variant.get("weight", 1)) for variant in self.raw["variants"]]

    def observable_fields(self) -> list[str]:
        return [field.name for field in self._fields.values() if field.observable]

    def all_field_names(self) -> list[str]:
        return [field.name for field in self._fields.values()]

    def task(self, task_id: str | None) -> dict | None:
        if task_id is None:
            return None
        for task in self.tasks:
            if task.get("id") == task_id:
                return task
        raise SpecError(f"spec 里没有任务 {task_id!r}")

    def transition(self, key: str, action: str) -> dict | None:
        return self.transitions.get(key, {}).get(action)

    # ---------------------------------------------------------------- 校验

    def _validate(self) -> None:
        errors: list[str] = []
        raw = self.raw

        if raw.get("spec_version") != SPEC_VERSION:
            errors.append(f"spec_version 必须是 {SPEC_VERSION!r}，收到 {raw.get('spec_version')!r}")
        for key in ("env_id", "state_schema", "actions", "variants", "transitions"):
            if key not in raw:
                errors.append(f"缺少顶层字段 {key!r}")
        if errors:
            raise SpecError("; ".join(errors))

        self._fields = self._parse_fields(errors)
        self._validate_actions(errors)
        self._validate_variants(errors)
        self._validate_tasks(errors)
        self._validate_invariants(errors)
        self._validate_transitions(errors)

        if errors:
            raise SpecError("spec 校验未通过：\n  - " + "\n  - ".join(errors))

    def _parse_fields(self, errors: list[str]) -> dict[str, FieldSpec]:
        fields: dict[str, FieldSpec] = {}
        schema = self.raw["state_schema"]
        if not isinstance(schema, dict) or not schema:
            errors.append("state_schema 必须是非空 dict")
            return fields
        for name, body in schema.items():
            if not isinstance(body, dict):
                errors.append(f"state_schema[{name!r}] 必须是 dict")
                continue
            kind = body.get("type")
            if kind not in FIELD_TYPES:
                errors.append(f"state_schema[{name!r}].type 非法：{kind!r}")
                continue
            values = body.get("values", ())
            if kind == "enum":
                if not isinstance(values, list) or not values:
                    errors.append(f"state_schema[{name!r}] 是 enum，必须给出非空 values")
                    continue
                values = tuple(values)
            fields[name] = FieldSpec(
                name=name,
                type=kind,
                values=values,
                minimum=body.get("min"),
                maximum=body.get("max"),
                observable=bool(body.get("observable", True)),
                describe=body.get("describe", ""),
            )
        return fields

    def _validate_actions(self, errors: list[str]) -> None:
        actions = self.raw["actions"]
        if not isinstance(actions, dict) or not actions:
            errors.append("actions 必须是非空 dict")
            return
        for name, body in actions.items():
            if not isinstance(body, dict):
                errors.append(f"actions[{name!r}] 必须是 dict")
                continue
            if "pre" in body:
                try:
                    predicate.validate(body["pre"], f"actions[{name!r}].pre")
                except SpecError as error:
                    errors.append(str(error))

    def _validate_variants(self, errors: list[str]) -> None:
        variants = self.raw["variants"]
        if not isinstance(variants, list) or not variants:
            errors.append("variants 必须是非空列表")
            return
        seen: set[str] = set()
        for variant in variants:
            name = variant.get("name")
            if not name:
                errors.append("variant 缺少 name")
                continue
            if name in seen:
                errors.append(f"variant 重名：{name!r}")
            seen.add(name)
            weight = variant.get("weight", 1)
            if not isinstance(weight, (int, float)) or weight <= 0:
                errors.append(f"variant[{name!r}].weight 必须是正数")
            try:
                self.check_state(variant.get("initial"))
            except SpecError as error:
                errors.append(f"variant[{name!r}].initial 非法：{error}")

    def _validate_tasks(self, errors: list[str]) -> None:
        tasks = self.raw.get("tasks", [])
        if not isinstance(tasks, list):
            errors.append("tasks 必须是列表")
            return
        seen: set[str] = set()
        variant_names = {variant.get("name") for variant in self.raw["variants"]}
        for task in tasks:
            task_id = task.get("id")
            if not task_id:
                errors.append("task 缺少 id")
                continue
            if task_id in seen:
                errors.append(f"task 重名：{task_id!r}")
            seen.add(task_id)
            if "variant" in task and task["variant"] not in variant_names:
                errors.append(f"task[{task_id!r}].variant 未声明：{task['variant']!r}")
            if "initial_state" in task:
                try:
                    self.check_state(task["initial_state"])
                except SpecError as error:
                    errors.append(f"task[{task_id!r}].initial_state 非法：{error}")
            if "variant" not in task and "initial_state" not in task:
                errors.append(f"task[{task_id!r}] 既没有 variant 也没有 initial_state")
            if "goal" not in task:
                errors.append(f"task[{task_id!r}] 缺少 goal")
            else:
                try:
                    predicate.validate(task["goal"], f"task[{task_id!r}].goal")
                except SpecError as error:
                    errors.append(str(error))
            budget = task.get("budget")
            if budget is not None and (not isinstance(budget, int) or budget <= 0):
                errors.append(f"task[{task_id!r}].budget 必须是正整数")

    def _validate_invariants(self, errors: list[str]) -> None:
        seen: set[str] = set()
        for invariant in self.invariants:
            name = invariant.get("name")
            if not name:
                errors.append("invariant 缺少 name")
                continue
            if name in seen:
                errors.append(f"invariant 重名：{name!r}")
            seen.add(name)
            if "predicate" not in invariant:
                errors.append(f"invariant[{name!r}] 缺少 predicate")
                continue
            try:
                predicate.validate(invariant["predicate"], f"invariant[{name!r}]")
            except SpecError as error:
                errors.append(str(error))

    def _validate_transitions(self, errors: list[str]) -> None:
        transitions = self.raw["transitions"]
        if not isinstance(transitions, dict):
            errors.append("transitions 必须是 dict")
            return
        declared = set(self.raw["actions"])
        for key, edges in transitions.items():
            try:
                parsed = json.loads(key)
            except ValueError:
                errors.append(f"转移键不是合法 JSON：{key!r}")
                continue
            try:
                self.check_state(parsed)
            except SpecError as error:
                errors.append(f"转移键 {key!r} 的状态非法：{error}")
                continue
            if state_key(parsed) != key:
                errors.append(f"转移键未规范化（应使用 state.state_key）：{key!r}")
            if not isinstance(edges, dict) or not edges:
                errors.append(f"转移 {key!r} 必须是非空 dict")
                continue
            for action, edge in edges.items():
                where = f"transitions[{key!r}][{action!r}]"
                if action not in declared:
                    errors.append(f"{where} 引用了未声明的动作")
                    continue
                if not isinstance(edge, dict):
                    errors.append(f"{where} 必须是 dict")
                    continue
                if not isinstance(edge.get("accepted"), bool):
                    errors.append(f"{where}.accepted 必须是 bool")
                if edge.get("accepted") and "state" not in edge:
                    errors.append(f"{where} 被接受，但缺少转移后的 state")
                if "state" in edge:
                    try:
                        self.check_state(edge["state"])
                    except SpecError as error:
                        errors.append(f"{where}.state 非法：{error}")
                evidence = edge.get("evidence")
                if evidence is not None:
                    if not isinstance(evidence, dict) or evidence.get("kind") not in EVIDENCE_KINDS:
                        errors.append(f"{where}.evidence.kind 必须是 {sorted(EVIDENCE_KINDS)}")
                    assert_json_value(evidence, where + ".evidence")

    # ---------------------------------------------------------------- 状态校验

    def check_state(self, state: Any, where: str = "状态") -> None:
        if not isinstance(state, dict):
            raise SpecError(f"{where} 必须是 dict，收到 {type(state).__name__}")
        unknown = set(state) - set(self._fields)
        if unknown:
            raise SpecError(f"{where} 含未声明字段：{sorted(unknown)}")
        missing = set(self._fields) - set(state)
        if missing:
            raise SpecError(f"{where} 缺少字段：{sorted(missing)}")
        for name, field in self._fields.items():
            value = state[name]
            assert_json_value(value, f"{where}.{name}")
            if field.type == "enum":
                if value not in field.values:
                    raise SpecError(f"{where}.{name}={value!r} 不在 {list(field.values)} 中")
            elif field.type == "int":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise SpecError(f"{where}.{name} 必须是 int，收到 {type(value).__name__}")
                if field.minimum is not None and value < field.minimum:
                    raise SpecError(f"{where}.{name}={value} 小于下限 {field.minimum}")
                if field.maximum is not None and value > field.maximum:
                    raise SpecError(f"{where}.{name}={value} 大于上限 {field.maximum}")
            elif field.type == "float":
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise SpecError(f"{where}.{name} 必须是数字")
            elif field.type == "str":
                if not isinstance(value, str):
                    raise SpecError(f"{where}.{name} 必须是字符串")
            elif field.type == "bool":
                if not isinstance(value, bool):
                    raise SpecError(f"{where}.{name} 必须是 bool")

    # ---------------------------------------------------------------- 报告

    def evidence_counts(self) -> dict[str, int]:
        counts = {kind: 0 for kind in sorted(EVIDENCE_KINDS)}
        for edges in self.transitions.values():
            for edge in edges.values():
                kind = (edge.get("evidence") or {}).get("kind")
                counts[kind if kind in counts else "unknown"] = (
                    counts.get(kind if kind in counts else "unknown", 0)
                ) + 1
        counts.pop("unknown", None) if counts.get("unknown") == 0 else None
        return counts

    def coverage(self) -> dict:
        """(状态 × 动作) 的建模覆盖率。这是"我还欠多少知识"的唯一量化口径。"""
        states = list(self.transitions)
        actions = self.action_names
        modeled = sum(len(edges) for edges in self.transitions.values())
        total = len(states) * len(actions)
        unmodeled: list[dict] = []
        for key in states:
            for action in actions:
                if action not in self.transitions[key]:
                    unmodeled.append({"state": key, "action": action})
        return {
            "states": len(states),
            "actions": len(actions),
            "pairs_modeled": modeled,
            "pairs_total": total,
            "rate": round(modeled / total, 4) if total else 0.0,
            "unmodeled": unmodeled,
        }

    def summary(self) -> dict:
        coverage = self.coverage()
        unmodeled = coverage.pop("unmodeled")
        return {
            "env_id": self.env_id,
            "domain": self.domain,
            "spec_version": self.spec_version,
            "digest": self.digest(),
            "source": self.source,
            "fields": self.all_field_names(),
            "observable_fields": self.observable_fields(),
            "actions": self.action_names,
            "variants": self.variant_names,
            "tasks": [task.get("id") for task in self.tasks],
            "invariants": [invariant.get("name") for invariant in self.invariants],
            "coverage": coverage,
            "evidence": self.evidence_counts(),
            "unmodeled_sample": unmodeled[:12],
            "provenance": self.provenance,
        }

    def __repr__(self) -> str:
        return f"<EnvSpec {self.env_id} spec{self.spec_version} digest={self.digest()}>"
